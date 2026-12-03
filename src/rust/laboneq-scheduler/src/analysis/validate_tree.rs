// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use laboneq_dsl::types::{HandleUid, SectionAlignment, SectionTimingMode, SignalUid};
use laboneq_ir::MatchTarget;
use laboneq_units::tinysample::tiny_samples;

use crate::error::{Error, Result};
use crate::scheduled_node::Kind;
use crate::{RepetitionMode, ScheduledNode};

/// Validates the scheduled tree for correctness.
///
/// * Checks that no acquisitions are present within match statements
///   when matching against targets other than sweep parameters.
///
/// * Ensures that match statements with handle targets are not nested
///   within Auto repetition modes or right-aligned sections.
///
/// * Checks in program order that each handle is acquired on a single signal,
///   before any match on it.
///
/// * Rejects phase resets that take time in strict timing sections, and loop preambles
///   that take time or step a PPC in strict timing loops.
pub(crate) fn validate_tree(node: &ScheduledNode) -> Result<()> {
    let ctx = ValidationContext::new();
    validate_tree_impl(node, &ctx, &mut HashMap::new())?;
    Ok(())
}

/// The signal of each handle acquired so far in program order.
type AcquiredHandles = HashMap<HandleUid, SignalUid>;

struct ValidationContext {
    repetition_mode: Option<RepetitionMode>,
    parent_alignment_mode: SectionAlignment,
    parent_timing_mode: SectionTimingMode,
}

impl ValidationContext {
    fn new() -> Self {
        Self {
            repetition_mode: None,
            parent_alignment_mode: SectionAlignment::Left,
            parent_timing_mode: SectionTimingMode::Relaxed,
        }
    }

    fn child_scope(&self, parent: &ScheduledNode) -> Self {
        let repetition_mode = match &parent.kind {
            Kind::Loop {
                repetition_mode, ..
            } => *repetition_mode,
            _ => None,
        };
        let schedule = parent.schedule();
        Self {
            repetition_mode: repetition_mode.or(self.repetition_mode),
            parent_alignment_mode: schedule.alignment_mode,
            parent_timing_mode: schedule.section_timing_mode,
        }
    }
}

fn validate_node(
    node: &ScheduledNode,
    ctx: &ValidationContext,
    handles: &mut AcquiredHandles,
) -> Result<()> {
    match &node.kind {
        Kind::Acquire { signal, handle } => {
            if let Some(previous) = handles.insert(*handle, *signal)
                && previous != *signal
            {
                return Err(Error::new(format!(
                    "Acquisition handle '{}' is associated with multiple signals, only one allowed.",
                    handle.0
                )));
            }
        }
        Kind::Match {
            uid,
            target: MatchTarget::Handle(handle),
            ..
        } => {
            if !handles.contains_key(handle) {
                return Err(Error::new(format!(
                    "Handle '{}' is used in a match before being acquired.",
                    handle.0
                )));
            }
            if ctx.repetition_mode == Some(RepetitionMode::Auto) {
                let msg = format!(
                    "Match statement '{}' with handle cannot be inside an Auto repetition mode.",
                    uid.0
                );
                return Err(Error::new(&msg));
            }
            if ctx.parent_alignment_mode == SectionAlignment::Right {
                let msg = format!(
                    "Match statement '{}' with handle cannot be a subsection of a right-aligned section.",
                    uid.0
                );
                return Err(Error::new(&msg));
            }
        }
        Kind::ClearPrecompensation { .. }
            if ctx.parent_alignment_mode == SectionAlignment::Right =>
        {
            return Err(Error::new(
                "Cannot reset the precompensation filter inside a right-aligned section.",
            ));
        }
        Kind::ResetOscillatorPhase { .. }
            if ctx.parent_timing_mode == SectionTimingMode::Strict && takes_time(node) =>
        {
            return Err(Error::new(
                "HW oscillator phase reset is not allowed in strict timing sections.",
            ));
        }
        Kind::Preamble if ctx.parent_timing_mode == SectionTimingMode::Strict => {
            validate_strict_preamble(node)?;
        }
        _ => {}
    }
    Ok(())
}

fn validate_strict_preamble(preamble: &ScheduledNode) -> Result<()> {
    for child in &preamble.children {
        match &child.node.kind {
            Kind::SetOscillatorFrequency { .. } if takes_time(&child.node) => {
                return Err(Error::new(
                    "HW oscillator frequency sweep is not allowed in strict timing sections.",
                ));
            }
            Kind::ResetOscillatorPhase { .. } if takes_time(&child.node) => {
                return Err(Error::new(
                    "HW oscillator phase reset is not allowed in strict timing sections.",
                ));
            }
            Kind::PpcStep { .. } => {
                return Err(Error::new(
                    "SHFPPC sweeps are not allowed in strict timing sections.",
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn takes_time(node: &ScheduledNode) -> bool {
    node.try_length() > Some(tiny_samples(0))
}

fn validate_match_children(
    node: &ScheduledNode,
    target: &MatchTarget,
    ctx: &ValidationContext,
    handles: &mut AcquiredHandles,
) -> Result<()> {
    let disallow_acquisitions = !matches!(target, MatchTarget::SweepParameter(_));

    for child in &node.children {
        validate_tree_impl(&child.node, &ctx.child_scope(node), handles)?;
        if disallow_acquisitions && subtree_has_acquisitions(&child.node) {
            return Err(Error::new(format!(
                "Acquisitions are not allowed within match statements when matching against {}",
                target.description()
            )));
        }
    }
    Ok(())
}

fn subtree_has_acquisitions(node: &ScheduledNode) -> bool {
    match &node.kind {
        Kind::Acquire { .. } => true,
        _ => node
            .children
            .iter()
            .any(|child| subtree_has_acquisitions(&child.node)),
    }
}

fn validate_tree_impl(
    node: &ScheduledNode,
    ctx: &ValidationContext,
    handles: &mut AcquiredHandles,
) -> Result<()> {
    validate_node(node, ctx, handles)?;
    if node.children.is_empty() {
        return Ok(());
    }
    let mut seen_sections = HashSet::new();

    match &node.kind {
        Kind::Match { target, .. } => {
            validate_match_children(node, target, ctx, handles)?;
        }
        _ => {
            let child_ctx = ctx.child_scope(node);
            for child in node.children.iter() {
                // Validate child recursively
                validate_tree_impl(&child.node, &child_ctx, handles)?;

                // Validate play_after constraints
                if let Some(uid) = child.node.kind.section_uid() {
                    for play_after in child.node.play_after().iter() {
                        if !seen_sections.contains(play_after) {
                            let msg = format!(
                                "Section '{}' should play after section '{}' that is not defined before it on the same level.",
                                uid.0, play_after.0
                            );
                            return Err(Error::new(&msg));
                        }
                    }
                    seen_sections.insert(uid);
                }
            }
        }
    }
    Ok(())
}
