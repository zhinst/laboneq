// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use anyhow::Context;
use itertools::Itertools;
use laboneq_dsl::types::{HandleUid, SectionAlignment, SectionTimingMode, SectionUid, SignalUid};
use laboneq_units::tinysample::{
    TinySamples, seconds_to_tinysamples, tiny_samples, tinysamples_to_seconds,
};
use num_integer::lcm;
use std::collections::HashMap;

use super::{FeedbackCalculator, TimingResult};
use crate::error::{Error, Result};
use crate::schedule_info::{Access, CoprocessorValue};
use crate::scheduled_node::Kind;
use crate::scheduled_node::NodeChild;
use crate::signal_grids::SignalGrids;
use crate::timing_resolver::timing_result::TimingWarning;
use crate::utils::{ceil_to_grid, checked_ceil_to_grid, checked_floor_to_grid};
use crate::{RepetitionMode, ScheduledNode};
use laboneq_ir::MatchTarget;

fn section_name(kind: &Kind) -> String {
    kind.section_uid()
        .map_or("unknown".to_string(), |uid| uid.0.to_string())
}

/// Calculate the timing for the given node.
///
/// This function traverses the experiment tree depth-first, computing start times and durations
/// for each node based on its type and properties.
///
/// The underlying promise is that this function does not remove or add any nodes to the tree,
/// it only updates timing information and node order where applicable.
///
/// If feedback is used in the experiment, a feedback calculator must be provided to compute
/// latencies for match sections that depend on acquisition results. Absolute start times
/// only serve these latencies, so they are kept up to date only if `has_feedback_match`.
///
/// Returns a `TimingResult` containing any timing warnings (e.g., sections delayed due to
/// feedback latency constraints) that were encountered during scheduling.
pub(crate) fn calculate_timing(
    node: &mut ScheduledNode,
    grids: &SignalGrids,
    feedback_calculator: Option<&impl FeedbackCalculator>,
) -> Result<TimingResult> {
    let mut result = TimingResult::new();
    let mut ctx = CalculatorContext {
        grids,
        has_feedback_match: has_feedback_match(node),
        acquires_by_handle: HashMap::new(),
        feedback_calculator,
        active_section_stack: Vec::new(),
        timing_result: &mut result,
    };
    let absolute_start = tiny_samples(0);
    calculate_node_timing(node, absolute_start, &mut ctx)?;
    Ok(result)
}

struct FeedbackAcquisitionOperation {
    length: TinySamples,
    absolute_start: TinySamples,
    signal: SignalUid,
}

struct CalculatorContext<'a, T: FeedbackCalculator> {
    grids: &'a SignalGrids,
    has_feedback_match: bool,
    acquires_by_handle: HashMap<HandleUid, FeedbackAcquisitionOperation>,
    feedback_calculator: Option<&'a T>,
    active_section_stack: Vec<SectionUid>,
    timing_result: &'a mut TimingResult,
}

impl<T: FeedbackCalculator> CalculatorContext<'_, T> {
    fn enter_section(&mut self, section_uid: SectionUid) {
        self.active_section_stack.push(section_uid);
    }

    fn exit_section(&mut self) {
        self.active_section_stack.pop();
    }

    fn expect_section(&self) -> SectionUid {
        self.active_section_stack
            .last()
            .cloned()
            .expect("Internal error: No active section")
    }

    /// Register a feedback acquisition event.
    ///
    /// Only the latest acquisition for each handle is stored.
    fn register_feedback_acquisition_event(
        &mut self,
        handle: HandleUid,
        signal: SignalUid,
        length: TinySamples,
        absolute_start: TinySamples,
    ) {
        self.acquires_by_handle.insert(
            handle,
            FeedbackAcquisitionOperation {
                length,
                absolute_start,
                signal,
            },
        );
    }
}

/// Timing constraints from siblings that access the same coprocessor values.
#[derive(Default)]
struct AccessConstraints {
    /// Bounds from the most recently arranged writer of each value.
    written: HashMap<CoprocessorValue, TinySamples>,
    /// Tightest bounds from all arranged readers and writers of each value.
    accessed: HashMap<CoprocessorValue, TinySamples>,
}

/// Returns whether `node` or one of its descendants is a match on an acquisition handle.
fn has_feedback_match(node: &ScheduledNode) -> bool {
    matches!(&node.kind, Kind::Match{target, ..} if matches!(target, MatchTarget::Handle(_)))
        || node
            .children
            .iter()
            .any(|child| has_feedback_match(&child.node))
}

/// Calculate timing for a single node.
fn calculate_node_timing(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    if let Some(uid) = node.kind.section_uid() {
        ctx.enter_section(uid)
    };
    let absolute_start = match &node.kind {
        Kind::Root => schedule_root(node, absolute_start, ctx),
        Kind::Preamble => {
            schedule_loop_iteration_preamble(node, ctx.grids)?;
            Ok(absolute_start)
        }
        Kind::Section { .. } => {
            schedule_section(node, absolute_start, ctx)?;
            Ok(absolute_start)
        }
        Kind::Case { .. } => {
            schedule_section(node, absolute_start, ctx)?;
            Ok(absolute_start)
        }
        Kind::Loop { compressed, .. } => schedule_loop(node, *compressed, absolute_start, ctx),
        Kind::LoopIteration => {
            schedule_section(node, absolute_start, ctx)?;
            Ok(absolute_start)
        }
        Kind::Match { .. } => schedule_match(node, absolute_start, ctx),
        Kind::Acquire { signal, handle } => {
            ctx.register_feedback_acquisition_event(
                *handle,
                *signal,
                node.length(),
                absolute_start,
            );
            Ok(absolute_start)
        }

        Kind::PlayPulse { .. }
        | Kind::ChangeOscillatorPhase { .. }
        | Kind::Delay { .. }
        | Kind::PpcStep { .. }
        | Kind::SetOscillatorFrequency { .. }
        | Kind::ResetOscillatorPhase { .. }
        | Kind::InitialOscillatorFrequency { .. }
        | Kind::ClearPrecompensation { .. }
        | Kind::MarkStale { .. }
        | Kind::Expect { .. } => Ok(absolute_start),
    }?;
    if let Some(schedule) = &mut node.schedule {
        schedule.absolute_start = absolute_start;
    }
    if node.kind.section_uid().is_some() {
        ctx.exit_section();
    }
    Ok(absolute_start)
}

/// Update absolute offsets of a child node and its descendants.
fn update_absolute_start(
    child: &mut NodeChild,
    parent_absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) {
    if !ctx.has_feedback_match {
        return;
    }
    let absolute_start = parent_absolute_start + child.offset;
    let node = &mut child.node;
    if let Kind::Acquire { signal, handle } = node.kind {
        ctx.register_feedback_acquisition_event(handle, signal, node.length(), absolute_start);
    }
    let Some(schedule) = &mut node.schedule else {
        return;
    };
    if absolute_start == schedule.absolute_start {
        return;
    }
    schedule.absolute_start = absolute_start;
    for child in node.children.iter_mut() {
        update_absolute_start(child, absolute_start, ctx);
    }
}

fn schedule_root(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let mut length = tiny_samples(0);
    for child in node.children.iter_mut() {
        calculate_node_timing(&mut child.node, absolute_start, ctx)?;
        length = length.max(child.node.length());
    }
    length = checked_ceil_to_grid(
        length.value(),
        node.schedule().grid.value(),
        node.schedule().section_timing_mode,
    )
    .with_context(|| {
        format!(
            "While scheduling root section of length {}",
            tinysamples_to_seconds(length)
        )
    })?
    .into();
    node.resolve_length(length);
    Ok(absolute_start)
}

/// Schedule loop iteration preamble.
///
/// The loop iteration preamble's internal schedule obeys slightly different rules than a
/// regular section.
///
/// First, we schedule all PPC sweep steps and oscillator sweep steps. They always
/// can happen in parallel, because they are not observable: they cannot
/// overlap with any pulses or even acquisitions.
///
/// Finally, we insert the phase resets. These do have observable side effects:
///
/// 1. We must align them to the LO grid of 200 MHz
/// 2. Their timing w.r.t. to the pulses played in the experiment body is observable
///    as a phase offset.
///
/// For this reason, we place them on the right of the preamble, after all PPC and
/// oscillator frequency steps.
fn schedule_loop_iteration_preamble(node: &mut ScheduledNode, grids: &SignalGrids) -> Result<()> {
    let mut length = tiny_samples(0);

    // Schedule all PPC and oscillator frequency steps at time 0
    for child in node.children.iter_mut() {
        if matches!(
            &child.node.kind,
            Kind::PpcStep { .. } | Kind::SetOscillatorFrequency { .. }
        ) {
            child.offset = tiny_samples(0);
            length = length.max(child.node.length());
        }
    }
    let previous_steps_end = ceil_to_grid(length.value(), node.schedule().grid.value());

    // Schedule all phase resets at the end of the previous steps
    for child in node.children.iter_mut() {
        if matches!(&child.node.kind, Kind::ResetOscillatorPhase { .. }) {
            child.offset = ceil_to_grid(previous_steps_end, child.node.grid(grids).value()).into();
        }
        length = length.max(child.offset + child.node.length());
    }

    node.resolve_length(length);
    Ok(())
}

fn schedule_section(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<()> {
    match node.schedule().alignment_mode {
        SectionAlignment::Left => {
            arrange_left_aligned(node, absolute_start, ctx)?;
        }
        SectionAlignment::Right => {
            arrange_right_aligned(node, absolute_start, ctx)?;
        }
    }
    calculate_section_length(node, absolute_start, ctx)?;
    Ok(())
}

/// Arrange children of a left-aligned section.
fn arrange_left_aligned(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<()> {
    let mut signal_start_constraints = HashMap::new();
    let mut play_after_constraints = HashMap::new();
    let mut access_constraints = AccessConstraints::default();
    let timing_mode = node.schedule().section_timing_mode;

    for child in node.children.iter_mut() {
        // Determine earliest possible start based on signals
        let mut start = tiny_samples(0);
        for signal in child.node.signals() {
            let signal_start = signal_start_constraints
                .entry(signal)
                .or_insert(tiny_samples(0));
            start = start.max(*signal_start);
        }
        // Determine earliest possible start time based on variable access
        for (value, child_access) in child.node.accesses() {
            if let Some(access_start) = match child_access {
                Access::Read => access_constraints.written.get(&value).copied(),
                Access::Write => access_constraints.accessed.get(&value).copied(),
            } {
                start = start.max(access_start);
            }
        }

        // Handle play after constraints
        for play_after in child.node.play_after().iter() {
            let pa_start = play_after_constraints
                .get(play_after)
                .expect("Expected play after constraint");
            start = start.max(*pa_start);
        }

        // Align to grid
        start = checked_ceil_to_grid(
            start.value(),
            child.node.grid(ctx.grids).value(),
            timing_mode,
        )
        .with_context(|| {
            format!(
                "While aligning child start time {} to grid in section '{}'",
                tinysamples_to_seconds(start),
                section_name(&node.kind),
            )
        })?
        .into();

        // Calculate child timing
        let start = calculate_node_timing(&mut child.node, absolute_start + start, ctx)?;

        // Assign calculated start offset relative to parent
        child.offset = start - absolute_start;

        // Update play after constraints
        if let Some(uid) = child.node.kind.section_uid() {
            play_after_constraints.insert(uid, child.offset + child.node.length());
        }

        // Update signal constraints and variable access constraints
        let child_end = child.offset + child.node.length();
        for signal in child.node.signals() {
            if let Some(signal_offset) = signal_start_constraints.get_mut(&signal) {
                *signal_offset = child_end;
            }
        }
        for (value, access) in child.node.accesses() {
            let latest_end = access_constraints
                .accessed
                .entry(value)
                .or_insert(child_end);
            *latest_end = (*latest_end).max(child_end);
            if access == Access::Write {
                access_constraints.written.insert(value, child_end);
            }
        }
    }
    Ok(())
}

/// Arrange children of a right-aligned section.
fn arrange_right_aligned(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<()> {
    let mut signal_end_constraints = HashMap::new();
    let mut play_after_constraints: HashMap<&SectionUid, TinySamples> = HashMap::new();
    let mut access_constraints = AccessConstraints::default();
    let mut relative_offset = tiny_samples(0);
    let timing_mode = node.schedule().section_timing_mode;

    for child in node.children.iter_mut().rev() {
        let c_offset = calculate_node_timing(&mut child.node, absolute_start, ctx)?;
        assert_eq!(
            (c_offset - absolute_start).value(),
            0,
            "Changing a start time in right-aligned sections is not supported"
        );

        // Determine earliest possible start based on signals
        let mut child_offset = tiny_samples(0);
        for signal in child.node.signals() {
            let signal_start = signal_end_constraints
                .entry(signal)
                .or_insert(tiny_samples(0));
            child_offset = child_offset.min(*signal_start);
        }

        // Determine latest possible end time based on variable access
        for (value, child_access) in child.node.accesses() {
            let Some(access_start) = (match child_access {
                Access::Read => access_constraints.written.get(&value).copied(),
                Access::Write => access_constraints.accessed.get(&value).copied(),
            }) else {
                continue;
            };
            child_offset = child_offset.min(access_start);
        }

        child_offset = child_offset - child.node.length();

        // Handle play after constraints
        if let Some(uid) = child.node.kind.section_uid()
            && let Some(play_before) = play_after_constraints.get(&uid)
        {
            let pb_start = play_before.value() - child.node.length().value();
            child_offset = child_offset.value().min(pb_start).into();
        }

        // Align to grid
        child_offset = checked_floor_to_grid(
            child_offset.value(),
            child.node.grid(ctx.grids).value(),
            timing_mode,
        )
        .with_context(|| {
            format!(
                "While aligning child start time {} to grid in section '{}'",
                tinysamples_to_seconds(child_offset),
                section_name(&node.kind),
            )
        })?
        .into();

        // Assign calculated start offset relative to parent
        child.offset = child_offset;
        relative_offset = relative_offset.min(child_offset);

        // Update play after constraints
        child.node.play_after().iter().for_each(|s| {
            play_after_constraints
                .entry(s)
                .and_modify(|e| {
                    if e.value() > child_offset.value() {
                        *e = child_offset;
                    }
                })
                .or_insert(child_offset);
        });

        // Update signal constraints and variable access constraints
        for signal in child.node.signals() {
            if let Some(end) = signal_end_constraints.get_mut(&signal) {
                *end = child_offset;
            }
        }
        for (value, access) in child.node.accesses() {
            let earliest_start = access_constraints
                .accessed
                .entry(value)
                .or_insert(child_offset);
            *earliest_start = (*earliest_start).min(child_offset);
            if access == Access::Write {
                access_constraints.written.insert(value, child_offset);
            }
        }
    }

    // Align section start to grid
    let relative_offset: TinySamples = checked_floor_to_grid(
        relative_offset.value(),
        node.schedule().grid.value(),
        node.schedule().section_timing_mode,
    )
    .with_context(|| {
        format!(
            "While aligning start of section '{}' to grid",
            section_name(&node.kind)
        )
    })?
    .into();

    // Adjust children offsets to be relative to section start
    for child in node.children.iter_mut() {
        child.offset = child.offset - relative_offset;
        update_absolute_start(child, absolute_start, ctx);
    }
    Ok(())
}

/// Calculates the length of a section based on its children's lengths and offsets.
///
/// If the section has a forced length, it checks if the children fit within that length.
/// If they do not fit, an error is returned. If they fit, the section length is set to the forced length,
/// and the children's offsets are adjusted if necessary.
fn calculate_section_length(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<()> {
    let mut children_length = tiny_samples(0);
    for child in node.children.iter_mut() {
        children_length = children_length.max(child.offset + child.node.length());
    }
    children_length = checked_ceil_to_grid(
        children_length.value(),
        node.schedule().grid.value(),
        node.schedule().section_timing_mode,
    )
    .with_context(|| {
        format!(
            "While scheduling section '{}' of length {}",
            section_name(&node.kind),
            tinysamples_to_seconds(children_length)
        )
    })?
    .into();

    // Handle forced section length
    if let Some(max_length) = node.try_length() {
        let force_length: i64 = checked_ceil_to_grid(
            max_length.value(),
            node.schedule().grid.value(),
            node.schedule().section_timing_mode,
        )
        .with_context(|| {
            format!(
                "While enforcing section length {} for section '{}'",
                tinysamples_to_seconds(max_length),
                node.kind.section_uid().unwrap().0
            )
        })?;
        check_for_exceeded_section_length(
            force_length.into(),
            children_length,
            ctx.expect_section(),
        )?;
        node.resolve_length(children_length);
        adjust_section_length(node, force_length.into(), absolute_start, ctx)?;
        return Ok(());
    }

    node.resolve_length(children_length);
    Ok(())
}

fn check_for_exceeded_section_length(
    requested: TinySamples,
    actual: TinySamples,
    section_uid: SectionUid,
) -> Result<()> {
    if actual > requested {
        return Err(Error::new(format!(
            "Content of section '{}' ({}) does not fit into the requested fixed section length ({}).",
            section_uid.0,
            tinysamples_to_seconds(actual),
            tinysamples_to_seconds(requested),
        )));
    }
    Ok(())
}

/// Adjusts the length of a section and shifts its children if necessary.
fn adjust_section_length(
    node: &mut ScheduledNode,
    new_length: TinySamples,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<()> {
    // Callers currently pass in already rounded values, but we enforce the
    // strict mode invariant here as well to guard against future callers.
    let new_length: TinySamples = checked_ceil_to_grid(
        new_length.value(),
        node.schedule().grid.value(),
        node.schedule().section_timing_mode,
    )
    .with_context(|| {
        let name = node
            .kind
            .section_uid()
            .map_or("loop iteration".to_string(), |uid| format!("'{}'", uid.0));
        format!(
            "While adjusting length of section {} to {}",
            name,
            tinysamples_to_seconds(new_length)
        )
    })?
    .into();

    if let Some(current_length) = node.try_length()
        && new_length == current_length
    {
        return Ok(());
    }

    // Shift children if right-aligned
    if node.schedule().alignment_mode == SectionAlignment::Right {
        let delta = new_length - node.length();
        for child in node.children.iter_mut() {
            child.offset = child.offset + delta;
            update_absolute_start(child, absolute_start, ctx);
        }
    }
    node.resolve_length(new_length);
    Ok(())
}

fn create_insufficient_repetition_time_error_message(
    repetition_time: TinySamples,
    current_length: TinySamples,
    section_uid: SectionUid,
    iteration: usize,
) -> String {
    format!(
        "Specified repetition time ({}) is insufficient to fit the contents of '{}', iteration {} ({})",
        tinysamples_to_seconds(repetition_time),
        section_uid.0,
        iteration,
        tinysamples_to_seconds(current_length),
    )
}

fn schedule_compressed_loop(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Loop {
        uid: loop_uid,
        iterations,
        repetition_mode,
        ..
    } = node.kind
    else {
        unreachable!()
    };
    let schedule = node.schedule();
    let (grid, compressed_loop_grid, timing_mode) = (
        schedule.grid,
        schedule.compressed_loop_grid,
        schedule.section_timing_mode,
    );
    let iteration = node
        .children
        .iter_mut()
        .exactly_one()
        .expect("Expected exactly one iteration in compressed loop.");
    calculate_node_timing(&mut iteration.node, absolute_start, ctx)?;
    let mut length = iteration.node.length();
    if let Some(RepetitionMode::Constant { time }) = repetition_mode {
        let adjusted_time = checked_ceil_to_grid(time.value(), grid.value(), timing_mode)
            .with_context(|| {
                format!(
                    "While enforcing repetition time {} for loop '{}'",
                    tinysamples_to_seconds(time),
                    loop_uid.0
                )
            })?;
        if adjusted_time < length.value() {
            return Err(Error::new(
                create_insufficient_repetition_time_error_message(time, length, loop_uid, 0),
            ));
        }
        length = time;
    }
    let grid = lcm(grid.value(), compressed_loop_grid.value());
    length = checked_ceil_to_grid(length.value(), grid, timing_mode)
        .with_context(|| {
            format!(
                "While scheduling iteration length {} for loop '{}'",
                tinysamples_to_seconds(length),
                loop_uid.0
            )
        })?
        .into();
    adjust_section_length(&mut iteration.node, length, absolute_start, ctx)?;
    iteration.offset = tiny_samples(0);
    node.resolve_length(length * iterations.get().into());
    Ok(absolute_start)
}

fn schedule_generic_loop(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Loop { uid: loop_uid, .. } = node.kind else {
        unreachable!()
    };
    let (grid, timing_mode) = (node.schedule().grid, node.schedule().section_timing_mode);
    let mut child_offset = 0;
    for child in node.children.iter_mut() {
        child.offset = child_offset.into();
        calculate_node_timing(&mut child.node, absolute_start + child_offset.into(), ctx)?;
        let child_length =
            checked_ceil_to_grid(child.node.length().value(), grid.value(), timing_mode)
                .with_context(|| {
                    format!(
                        "While scheduling iteration length {} for loop '{}'",
                        tinysamples_to_seconds(child.node.length()),
                        loop_uid.0
                    )
                })?;
        adjust_section_length(&mut child.node, child_length.into(), absolute_start, ctx)?;
        child_offset += child_length;
    }
    Ok(absolute_start)
}

/// Schedule loop with auto repetition mode.
///
/// Each iteration is scheduled to have the same length as the longest iteration.
fn schedule_auto_repetition_mode_loop(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Loop { iterations, .. } = node.kind else {
        unreachable!()
    };
    let grid = node.schedule().grid;
    let mut longest_iteration = 0;
    let mut child_offset = 0;
    for child in node.children.iter_mut() {
        child.offset = child_offset.into();
        calculate_node_timing(&mut child.node, absolute_start + child_offset.into(), ctx)?;
        let length = ceil_to_grid(child.node.length().value(), grid.value());
        child_offset += length;
        longest_iteration = longest_iteration.max(length);
    }

    // Adjust all iterations to the longest length
    for (iteration, child) in node.children.iter_mut().enumerate() {
        adjust_section_length(
            &mut child.node,
            longest_iteration.into(),
            absolute_start,
            ctx,
        )?;
        child.offset = (longest_iteration * iteration as i64).into();
        update_absolute_start(child, absolute_start, ctx);
    }

    // Set loop length
    let loop_length = longest_iteration * iterations.get() as i64;
    node.resolve_length(loop_length.into());
    Ok(absolute_start)
}

fn schedule_constant_repetition_mode_loop(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Loop {
        uid: loop_uid,
        repetition_mode:
            Some(RepetitionMode::Constant {
                time: repetition_time,
            }),
        ..
    } = node.kind
    else {
        unreachable!()
    };
    let adjusted_time = checked_ceil_to_grid(
        repetition_time.value(),
        node.schedule().grid.value(),
        node.schedule().section_timing_mode,
    )
    .with_context(|| {
        format!(
            "While enforcing repetition time {} for loop '{}'",
            tinysamples_to_seconds(repetition_time),
            loop_uid.0
        )
    })?;
    let mut child_offset = 0;
    for (iteration, child) in node.children.iter_mut().enumerate() {
        child.offset = child_offset.into();
        calculate_node_timing(&mut child.node, absolute_start + child_offset.into(), ctx)?;
        if adjusted_time < child.node.length().value() {
            return Err(Error::new(
                create_insufficient_repetition_time_error_message(
                    repetition_time,
                    child.node.length(),
                    loop_uid,
                    iteration,
                ),
            ));
        }
        adjust_section_length(&mut child.node, adjusted_time.into(), absolute_start, ctx)?;
        child_offset += adjusted_time;
    }
    Ok(absolute_start)
}

fn schedule_loop(
    node: &mut ScheduledNode,
    is_compressed: bool,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Loop {
        repetition_mode, ..
    } = node.kind
    else {
        unreachable!()
    };
    if repetition_mode == Some(RepetitionMode::Auto)
        && node.schedule().section_timing_mode == SectionTimingMode::Strict
    {
        return Err(Error::new(
            "RepetitionMode.AUTO is not allowed with SectionTimingMode.STRICT",
        ));
    }
    if is_compressed {
        schedule_compressed_loop(node, absolute_start, ctx)?;
    } else {
        match repetition_mode {
            Some(RepetitionMode::Constant { .. }) => {
                schedule_constant_repetition_mode_loop(node, absolute_start, ctx)?;
            }
            Some(RepetitionMode::Auto) => {
                schedule_auto_repetition_mode_loop(node, absolute_start, ctx)?;
            }
            _ => {
                schedule_generic_loop(node, absolute_start, ctx)?;
            }
        }
        calculate_section_length(node, absolute_start, ctx)?;
    }
    Ok(absolute_start)
}

fn schedule_match(
    node: &mut ScheduledNode,
    absolute_start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Match { target, .. } = &node.kind else {
        unreachable!()
    };
    let absolute_start = if let MatchTarget::Handle(_) = target {
        schedule_feedback_match(node, absolute_start, ctx)?
    } else {
        absolute_start
    };
    for child in node.children.iter_mut() {
        calculate_node_timing(&mut child.node, absolute_start, ctx)?;
    }
    calculate_section_length(node, absolute_start, ctx)?;
    Ok(absolute_start)
}

fn schedule_feedback_match(
    node: &mut ScheduledNode,
    start: TinySamples,
    ctx: &mut CalculatorContext<impl FeedbackCalculator>,
) -> Result<TinySamples> {
    let Kind::Match {
        uid,
        target: MatchTarget::Handle(handle),
        local,
    } = &node.kind
    else {
        unreachable!()
    };
    // Get the latest acquire for the handle
    let latest_acquire = ctx
        .acquires_by_handle
        .get(handle)
        .expect("Acquires for handle not found");

    let feedback_calculator = ctx
        .feedback_calculator
        .ok_or_else(|| Error::new("Feedback is not supported on this device."))?;

    // Compute earliest execute time based on feedback latency
    let earliest_execute_table_entry = feedback_calculator
        .compute_feedback_latency(
            tinysamples_to_seconds(latest_acquire.absolute_start),
            tinysamples_to_seconds(latest_acquire.length),
            *local,
            latest_acquire.signal,
            &node.schedule().signals.iter().cloned().collect::<Vec<_>>(),
        )
        .map_err(Error::new)?;
    let earliest_execute_table_entry = seconds_to_tinysamples(earliest_execute_table_entry);
    let earliest_execute_table_entry_ts = ceil_to_grid(
        earliest_execute_table_entry.value(),
        node.schedule().grid.value(),
    );

    // Warn (or reject in strict mode) if start time is shifted
    if earliest_execute_table_entry_ts > start.value() {
        let delay =
            tinysamples_to_seconds((earliest_execute_table_entry_ts - start.value()).into());
        if node.schedule().section_timing_mode == SectionTimingMode::Strict {
            return Err(Error::new(format!(
                "Match section '{}' start time is shifted by {} due to feedback \
                 latency constraints. This is not allowed in strict timing mode.",
                uid.0, delay
            )));
        }
        ctx.timing_result
            .add_warning(TimingWarning::MatchStartShifted {
                section_uid: *uid,
                delay,
            });
    }

    let start = start.max(earliest_execute_table_entry_ts.into());
    Ok(start)
}

#[cfg(test)]
mod tests;
