// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use laboneq_dsl::ExperimentNode;
use laboneq_dsl::operation::Operation;
use laboneq_dsl::types::{ParameterUid, SweepParameter};
use laboneq_ir::builders::SectionBuilder;
use laboneq_ir::node::IrNode;
use laboneq_ir::node::NodeChild;
use laboneq_ir::{
    Acquire, Case, ChangeOscillatorPhase, IrKind, Loop, LoopKind, Match, ParameterLookup, PlayPulse,
};
use laboneq_units::tinysample::{seconds_to_tinysamples, tiny_samples};

use crate::ScheduledNode;
use crate::error::Result;
use crate::parameter_resolver::ParameterResolver;
use crate::resolve_parameters::resolve_parameter_fields;
use crate::scheduled_node::Kind;
use crate::scheduled_node::Source;
use crate::signal_grids::SignalGrids;
use crate::utils::round_to_grid;

/// Builds the IR tree from the scheduled tree, with every parameter resolved.
///
/// Expects the loops over sweep parameters to be unrolled.
pub(crate) fn build_ir(
    root: ScheduledNode<'_>,
    grids: &SignalGrids,
    parameters: &HashMap<ParameterUid, SweepParameter>,
    nt_parameters: &dyn ParameterLookup,
) -> Result<IrNode> {
    let builder = IrBuilder { grids };
    let resolver = ParameterResolver::new(parameters, nt_parameters);
    builder.build_node(root, &resolver)
}

struct IrBuilder<'a> {
    grids: &'a SignalGrids,
}

impl IrBuilder<'_> {
    fn build_node(
        &self,
        node: ScheduledNode<'_>,
        resolver: &ParameterResolver<'_>,
    ) -> Result<IrNode> {
        let ScheduledNode {
            kind,
            source,
            length,
            children,
            ..
        } = node;
        let mut ir_kind = self.ir_kind(&kind, source);
        resolve_parameter_fields(&mut ir_kind, resolver)?;

        let length = length.known().expect("Expected node to have length");
        let mut ir_node = IrNode::new_with_capacity(ir_kind, length, children.len());
        if let Kind::Loop {
            parameters,
            iterations,
            ..
        } = &kind
        {
            let mut resolver = resolver.child_scope(parameters)?;
            assert!(
                parameters.is_empty() || children.len() == iterations.get() as usize,
                "expected loops over sweep parameters to be unrolled"
            );
            for (iteration, child) in children.into_iter().enumerate() {
                for &parameter in parameters {
                    resolver.set_iteration(parameter, iteration)?;
                }
                ir_node.children.push(NodeChild {
                    offset: child.offset,
                    node: self.build_node(child.node, &resolver)?,
                });
            }
        } else {
            for child in children {
                ir_node.add_child(child.offset, self.build_node(child.node, resolver)?);
            }
        }
        Ok(ir_node)
    }

    fn ir_kind(&self, kind: &Kind, source: Source<'_>) -> IrKind {
        match source {
            Source::Dsl(dsl) => self.kind_from_dsl(kind, dsl),
            Source::Owned(ir_kind) => *ir_kind,
            Source::None => kind_from_scheduler_kind(kind),
        }
    }

    fn kind_from_dsl(&self, kind: &Kind, dsl: &ExperimentNode) -> IrKind {
        match (kind, &dsl.kind) {
            (Kind::PlayPulse { .. }, Operation::PlayPulse(obj)) => IrKind::PlayPulse(PlayPulse {
                signal: obj.signal,
                pulse: obj
                    .pulse
                    .expect("Internal error: Pulse play without a pulse"),
                amplitude: obj.amplitude,
                phase: obj.phase,
                increment_oscillator_phase: obj.increment_oscillator_phase,
                set_oscillator_phase: obj.set_oscillator_phase,
                parameters: obj.parameters.clone(),
                pulse_parameters: obj.pulse_parameters.clone(),
                markers: obj.markers.clone(),
            }),
            (Kind::ChangeOscillatorPhase { .. }, Operation::PlayPulse(obj)) => {
                IrKind::ChangeOscillatorPhase(ChangeOscillatorPhase {
                    signal: obj.signal,
                    increment: obj.increment_oscillator_phase,
                    set: obj.set_oscillator_phase,
                })
            }
            // The integration length is the DSL length on the signal's grid, even where the
            // scheduled length of the acquisition is longer.
            (Kind::Acquire { .. }, Operation::Acquire(obj)) => {
                let length =
                    seconds_to_tinysamples(obj.length.expect("Expected Acquire to have length"));
                let (grid, _) = self.grids.of(&obj.signal);
                IrKind::Acquire(Acquire {
                    signal: obj.signal,
                    handle: obj.handle,
                    integration_length: tiny_samples(round_to_grid(length.value(), grid.value())),
                    kernels: obj.kernel.clone(),
                    parameters: obj.parameters.clone(),
                    pulse_parameters: obj.pulse_parameters.clone(),
                    acquisition_type: obj
                        .acquisition_type
                        .expect("Expected Acquire to have acquisition type"),
                })
            }
            (Kind::MarkStale { .. }, Operation::MarkStale(obj)) => IrKind::MarkStale(obj.target),
            (Kind::Expect { .. }, Operation::Expect(obj)) => IrKind::Expect(obj.condition),
            (
                Kind::Loop {
                    uid,
                    iterations,
                    parameters,
                    ..
                },
                operation,
            ) => {
                let kind = match operation {
                    Operation::AveragingLoop(obj) => LoopKind::Averaging {
                        mode: obj.averaging_mode,
                    },
                    Operation::Sweep(_) => LoopKind::Sweeping {
                        parameters: parameters.clone(),
                    },
                    Operation::PrngLoop(obj) => LoopKind::Prng {
                        sample_uid: obj.sample_uid,
                    },
                    _ => panic!("Internal error: Loop built from a non-loop operation"),
                };
                IrKind::Loop(Loop {
                    uid: *uid,
                    iterations: *iterations,
                    kind,
                })
            }
            (Kind::Section { .. }, Operation::Section(obj)) => {
                let mut section = SectionBuilder::new(obj.uid);
                for trigger in &obj.triggers {
                    section = section.add_trigger(trigger.signal, trigger.state);
                }
                IrKind::Section(section.build())
            }
            (Kind::Section { .. }, Operation::PrngSetup(obj)) => IrKind::Section(
                SectionBuilder::new(obj.uid)
                    .prng_setup(obj.range, obj.seed)
                    .build(),
            ),
            _ => panic!("Internal error: {kind:?} built from an unexpected operation"),
        }
    }
}

fn kind_from_scheduler_kind(kind: &Kind) -> IrKind {
    match kind {
        Kind::Root => IrKind::Root,
        Kind::LoopIteration => IrKind::LoopIteration,
        Kind::Preamble => IrKind::LoopIterationPreamble,
        Kind::Section { uid, .. } => IrKind::Section(SectionBuilder::new(*uid).build()),
        Kind::Match { uid, target, local } => IrKind::Match(Match {
            uid: *uid,
            target: target.clone(),
            local: *local,
        }),
        Kind::Case { uid, state } => IrKind::Case(Case {
            uid: *uid,
            state: *state,
        }),
        Kind::Delay { signal } => IrKind::Delay { signal: *signal },
        Kind::ClearPrecompensation { signal } => IrKind::ClearPrecompensation { signal: *signal },
        Kind::ResetOscillatorPhase { signals, .. } => IrKind::ResetOscillatorPhase {
            signals: (*signals).to_vec(),
        },
        _ => panic!("Internal error: {kind:?} without a source"),
    }
}
