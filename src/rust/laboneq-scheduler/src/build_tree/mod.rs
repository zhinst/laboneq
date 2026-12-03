// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::num::NonZeroU32;

use anyhow::Context;
use laboneq_dsl::hqcs::Predicate;
use laboneq_dsl::operation::{
    Acquire as AcquireDsl, Delay as DelayDsl, LoopInfo, Operation, PlayPulse as PlayPulseDsl,
    PrngSetup as PrngSetupDsl, Section as SectionDsl,
};
use laboneq_dsl::types::{
    PulseUid, RepetitionMode as RepetitionModeDsl, SectionTimingMode, SignalUid, ValueOrParameter,
};
use laboneq_dsl::{ExperimentNode, NodeChild};
use laboneq_ir::ParameterLookup;
use laboneq_units::tinysample::{seconds_to_tinysamples, tiny_samples};

use crate::build_tree::local_context::LocalContext;
use crate::error::{Error, Result};
use crate::experiment_context::ExperimentContext;
use crate::schedule_info::{CoprocessorValue, RepetitionMode, ScheduleInfoBuilder};
use crate::scheduled_node::Kind;
use crate::scheduled_node::{Length, Source};
use crate::signal_grids::SignalGrids;
use crate::utils::checked_round_to_grid;
use crate::{ScheduledNode, SignalInfo};

mod local_context;
mod match_case;
mod reset_phase;
use match_case::build_match;

pub(crate) use reset_phase::handle_reset_oscillator_phase;

/// Builds the scheduled tree of the real-time part of an experiment.
///
/// The pass will apply the given near-time parameters where applicable.
pub(crate) fn build_tree<'a, T: SignalInfo + Sized>(
    node: &'a ExperimentNode,
    ctx: &ExperimentContext<T>,
    nt_parameters: &dyn ParameterLookup,
    grids: &SignalGrids,
) -> Result<ScheduledNode<'a>> {
    let mut local_ctx = LocalContext::new(&ctx.parameters, nt_parameters, grids);

    let mut root = ScheduledNode::with_children(
        Kind::Root,
        Source::None,
        ScheduleInfoBuilder::new().build(),
        node.children.len(),
    );
    build_children(&mut root, &node.children, ctx, &mut local_ctx)?;
    Ok(root)
}

/// Builds the scheduled nodes of an Experiment node, adding them to `parent` as children.
fn build_node<'a, T: SignalInfo + Sized>(
    parent: &mut ScheduledNode<'a>,
    node: &'a ExperimentNode,
    ctx: &ExperimentContext<T>,
    local_ctx: &mut LocalContext,
) -> Result<()> {
    let built = match &node.kind {
        Operation::Section(section) => {
            build_section(section, Source::Dsl(node), &node.children, ctx, local_ctx)?
        }
        Operation::PrngLoop(_) | Operation::Sweep(_) | Operation::AveragingLoop(_) => {
            build_sweep(node, ctx, local_ctx)?
        }
        Operation::PlayPulse(play_pulse) => {
            build_play_pulse(play_pulse, node, ctx.updated_pulses, local_ctx)?
        }
        Operation::Acquire(acquire) => build_acquire(acquire, node, local_ctx)?,
        Operation::Delay(delay) => {
            if delay.precompensation_clear {
                parent.add_child(tiny_samples(0), create_precompensation_node(delay.signal));
            }
            build_delay(delay, local_ctx)?
        }
        Operation::ResetOscillatorPhase(reset) => {
            let signals = collect_signals_from_uids(&reset.signals, ctx)?;
            handle_reset_oscillator_phase(
                &signals,
                ctx,
                local_ctx.grids.system_grid(),
                local_ctx
                    .section_uid
                    .expect("Internal error: Phase reset not in a section"),
            )?
        }
        Operation::Case(_) => {
            return Err(Error::new(
                "Internal error: Case must be used within a match block.",
            ));
        }
        Operation::Match(_) => build_match(node, ctx, local_ctx)?,
        Operation::PrngSetup(obj) => build_prng_setup(obj, node, ctx, local_ctx)?,
        Operation::RealTimeBoundary => {
            for child in &node.children {
                build_node(parent, child, ctx, local_ctx)?;
            }
            return Ok(());
        }
        Operation::Root => {
            panic!(
                "Internal error: Scheduling is supported only for real-time part of an experiment."
            )
        }
        Operation::NearTimeCallback(_) => {
            panic!("Internal error: Near-time callbacks cannot exist in real-time.")
        }
        Operation::SetNode(_) => panic!("Internal error: Set node cannot exist in real-time."),
        Operation::MarkStale(mark_stale) => ScheduledNode::childless(
            Kind::MarkStale {
                target: mark_stale.target.into(),
            },
            Source::Dsl(node),
            Length::Known(tiny_samples(0)),
        ),
        Operation::Expect(expect) => {
            let value = match expect.condition {
                Predicate::Comparison { variable, .. } => CoprocessorValue::Variable(variable),
                Predicate::IsLive(target) => target.into(),
            };
            ScheduledNode::childless(
                Kind::Expect { value },
                Source::Dsl(node),
                Length::Known(tiny_samples(0)),
            )
        }
        Operation::Send(_) | Operation::DoUntil(_) => {
            return Err(Error::new(
                "Internal error: HQCS operations must be lowered or refused before scheduling.",
            ));
        }
    };
    parent.add_child(tiny_samples(0), built);
    Ok(())
}

/// Helper to collect signal references from UIDs
fn collect_signals_from_uids<'a, T: SignalInfo>(
    signal_uids: &[SignalUid],
    ctx: &'a ExperimentContext<T>,
) -> Result<Vec<&'a T>> {
    signal_uids.iter().map(|s| ctx.get_signal(s)).collect()
}

/// Builds the scheduled nodes of a list of Experiment nodes, attaching each directly
/// as a child of `parent`.
fn build_children<'a>(
    parent: &mut ScheduledNode<'a>,
    children: &'a [NodeChild],
    ctx: &ExperimentContext<impl SignalInfo + Sized>,
    local_ctx: &mut LocalContext,
) -> Result<()> {
    for child in children {
        build_node(parent, child, ctx, local_ctx)?;
    }
    Ok(())
}

/// Builds the scheduled node of an Experiment loop.
fn build_sweep<'a, T: SignalInfo + Sized>(
    node: &'a ExperimentNode,
    ctx: &ExperimentContext<T>,
    local_ctx: &mut LocalContext,
) -> Result<ScheduledNode<'a>> {
    let mut loop_info = node
        .kind
        .loop_info()
        .ok_or_else(|| Error::new("Expected a loop"))?;

    // If this is a parameter sweep, derive the loop's iteration count from the length of the parameter(s),
    // instead of taking `Sweep.count`. This way we account for parameter slicing due to chunking.
    if let Some(param) = loop_info.parameters.first() {
        let len = ctx.sweep_parameter(param)?.len();
        loop_info.count = NonZeroU32::new(len as u32)
            .ok_or_else(|| Error::new("Swept parameter must have at least one value"))?;
    }

    let mut iteration = ScheduledNode::with_children(
        Kind::LoopIteration,
        Source::None,
        ScheduleInfoBuilder::new()
            .signals(node.kind.reserved_signals().iter().copied().collect())
            .alignment_mode(*loop_info.alignment)
            .section_timing_mode(*loop_info.section_timing_mode)
            .build(),
        node.children.len() + 1, // +1 for preamble
    );
    local_ctx
        .with_loop(
            *loop_info.uid,
            loop_info.parameters,
            *loop_info.section_timing_mode,
            |c| build_children(&mut iteration, &node.children, ctx, c),
        )
        .flatten()?;

    let root_loop = create_root_loop(node, iteration, &loop_info);
    Ok(root_loop)
}

/// Create the root loop node
fn create_root_loop<'a>(
    node: &'a ExperimentNode,
    iteration: ScheduledNode<'a>,
    loop_info: &LoopInfo<'_>,
) -> ScheduledNode<'a> {
    let kind = Kind::Loop {
        uid: *loop_info.uid,
        iterations: loop_info.count,
        compressed: loop_info.parameters.is_empty() && loop_info.count.get() > 1,
        parameters: loop_info.parameters.to_vec(),
        reset_oscillator_phase: loop_info.reset_oscillator_phase,
        repetition_mode: loop_info
            .repetition_mode
            .as_ref()
            .map(transform_repetition_mode),
    };
    let schedule = ScheduleInfoBuilder::new()
        .alignment_mode(*loop_info.alignment)
        .section_timing_mode(*loop_info.section_timing_mode)
        .build();
    let mut root = ScheduledNode::with_children(kind, Source::Dsl(node), schedule, 1);
    root.add_child(tiny_samples(0), iteration);
    root
}

fn transform_repetition_mode(mode: &RepetitionModeDsl) -> RepetitionMode {
    match mode {
        RepetitionModeDsl::Auto => RepetitionMode::Auto,
        RepetitionModeDsl::Constant { time } => RepetitionMode::Constant {
            time: seconds_to_tinysamples(*time),
        },
        RepetitionModeDsl::Fastest => RepetitionMode::Fastest,
    }
}

/// Builds the scheduled node of `section`, backed by `source`.
fn build_section<'a>(
    section: &SectionDsl,
    source: Source<'a>,
    children: &'a [NodeChild],
    ctx: &ExperimentContext<impl SignalInfo>,
    local_ctx: &mut LocalContext,
) -> Result<ScheduledNode<'a>> {
    let kind = Kind::Section {
        uid: section.uid,
        has_triggers: !section.triggers.is_empty(),
        on_system_grid: section.on_system_grid,
    };
    let schedule = ScheduleInfoBuilder::new()
        .signals(section.reserved_signals.iter().copied().collect())
        .alignment_mode(section.alignment)
        .play_after(section.play_after.clone())
        .section_timing_mode(section.section_timing_mode)
        .build();

    let mut root = ScheduledNode::with_children(kind, source, schedule, children.len());
    if let Some(length) = section.length {
        root.resolve_length(seconds_to_tinysamples(length));
    }
    root.schedule_mut()
        .signals
        .extend(section.triggers.iter().map(|trigger| trigger.signal));

    local_ctx.with_section(section.uid, section.section_timing_mode, |local_ctx| {
        build_children(&mut root, children, ctx, local_ctx)
    })?;
    Ok(root)
}

fn build_play_pulse<'a>(
    obj: &PlayPulseDsl,
    node: &'a ExperimentNode,
    updated_pulses: &HashSet<PulseUid>,
    ctx: &LocalContext,
) -> Result<ScheduledNode<'a>> {
    let (grid, _) = ctx.grids.of(&obj.signal);
    if let Some(pulse) = obj.pulse {
        let kind = Kind::PlayPulse {
            signal: obj.signal,
            read_pulse: updated_pulses.contains(&pulse).then_some(pulse),
        };
        let mut length = Length::Unknown;
        if let Some(pulse_length) = obj.length {
            match pulse_length {
                ValueOrParameter::Value(v) => {
                    let tinysample_length = seconds_to_tinysamples(v);
                    let rounded_length = checked_round_to_grid(
                        tinysample_length.value(),
                        grid.value(),
                        ctx.section_timing_mode,
                    )
                    .with_context(|| {
                        format!(
                            "While scheduling pulse of length {} on signal '{}' in section '{}'",
                            v,
                            obj.signal.0,
                            ctx.section_name()
                        )
                    })?;

                    length = Length::Known(rounded_length.into());
                }
                ValueOrParameter::Parameter(p) => {
                    length = Length::Param(p);
                }
                _ => {}
            }
        }
        Ok(ScheduledNode::childless(kind, Source::Dsl(node), length))
    } else {
        Ok(ScheduledNode::childless(
            Kind::ChangeOscillatorPhase { signal: obj.signal },
            Source::Dsl(node),
            Length::Known(tiny_samples(0)),
        ))
    }
}

fn build_acquire<'a>(
    obj: &AcquireDsl,
    node: &'a ExperimentNode,
    ctx: &LocalContext,
) -> Result<ScheduledNode<'a>> {
    let raw_length = seconds_to_tinysamples(obj.length.expect("Expected Acquire to have length"));
    let (grid, _) = ctx.grids.of(&obj.signal);
    let integration_length =
        checked_round_to_grid(raw_length.value(), grid.value(), ctx.section_timing_mode)
            .with_context(|| {
                format!(
                    "While scheduling acquisition on signal '{}' in section '{}'",
                    obj.signal.0,
                    ctx.section_name()
                )
            })?;
    Ok(ScheduledNode::childless(
        Kind::Acquire {
            signal: obj.signal,
            handle: obj.handle,
        },
        Source::Dsl(node),
        Length::Known(integration_length.into()),
    ))
}

fn build_delay(obj: &DelayDsl, ctx: &LocalContext) -> Result<ScheduledNode<'static>> {
    let (grid, _) = ctx.grids.of(&obj.signal);
    let mut delay_length = Length::Unknown;
    match obj.time {
        ValueOrParameter::Value(v) => {
            let length = seconds_to_tinysamples(v);
            let length_tinysample = checked_round_to_grid(
                length.value(),
                grid.value(),
                ctx.section_timing_mode,
            )
            .map_err(|e| {
                Error::new(format!(
                    "While scheduling delay of length {} on signal '{}' in section '{}': {}",
                    v,
                    obj.signal.0,
                    ctx.section_name(),
                    e
                ))
            })?;
            delay_length = Length::Known(length_tinysample.into());
        }
        ValueOrParameter::Parameter(p) => {
            delay_length = Length::Param(p);
        }
        _ => {}
    }
    Ok(ScheduledNode::childless(
        Kind::Delay { signal: obj.signal },
        Source::None,
        delay_length,
    ))
}

fn create_precompensation_node(signal: SignalUid) -> ScheduledNode<'static> {
    ScheduledNode::childless(
        Kind::ClearPrecompensation { signal },
        Source::None,
        Length::Known(tiny_samples(0)),
    )
}

fn build_prng_setup<'a>(
    section: &PrngSetupDsl,
    node: &'a ExperimentNode,
    ctx: &ExperimentContext<impl SignalInfo>,
    local_ctx: &mut LocalContext,
) -> Result<ScheduledNode<'a>> {
    let children = &node.children;
    let mut root = ScheduledNode::with_children(
        Kind::Section {
            uid: section.uid,
            has_triggers: false,
            on_system_grid: false,
        },
        Source::Dsl(node),
        ScheduleInfoBuilder::new()
            .signals(section.reserved_signals.iter().copied().collect())
            .build(),
        children.len(),
    );

    local_ctx.with_section(section.uid, SectionTimingMode::default(), |local_ctx| {
        build_children(&mut root, children, ctx, local_ctx)
    })?;
    Ok(root)
}
