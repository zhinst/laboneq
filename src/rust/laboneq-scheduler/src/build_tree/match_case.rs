// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use laboneq_dsl::ExperimentNode;
use laboneq_dsl::operation::{
    Case as CaseDsl, Match as MatchDsl, Operation, Section as SectionDsl,
};
use laboneq_dsl::types::{MatchTarget, NumericLiteral, SectionAlignment, SweepParameter};
use laboneq_units::tinysample::tiny_samples;

use crate::build_tree::local_context::LocalContext;
use crate::build_tree::{build_children, build_section};
use crate::error::{Error, Result};
use crate::experiment_context::ExperimentContext;
use crate::schedule_info::{Access, CoprocessorValue, ScheduleInfoBuilder};
use crate::scheduled_node::Kind;
use crate::scheduled_node::Source;
use crate::{ScheduledNode, SignalInfo};

/// Builds the scheduled node of a match section.
///
/// This involves creating a [`ScheduledNode`] of kind [`Kind::Match`],
/// and building each of its child cases appropriately.
pub(super) fn build_match<'a>(
    node: &'a ExperimentNode,
    ctx: &ExperimentContext<impl SignalInfo>,
    local_ctx: &mut LocalContext,
) -> Result<ScheduledNode<'a>> {
    let section = try_cast_match(&node.kind);

    // A match on a near-time swept parameter collapses to the single case whose
    // state equals the parameter's value at the current near-time step.
    if let MatchTarget::SweepParameter(param_uid) = &section.target
        && let Some(nt_value) = local_ctx.parameter_resolver().near_time_value(param_uid)
    {
        return build_near_time_match(node, section, nt_value, ctx, local_ctx);
    }

    let mut schedule_builder = ScheduleInfoBuilder::new()
        .play_after(section.play_after.clone())
        .section_timing_mode(local_ctx.section_timing_mode);
    if let MatchTarget::Variable(variable) = section.target {
        schedule_builder =
            schedule_builder.access(CoprocessorValue::Variable(variable), Access::Read);
    }
    let kind = Kind::Match {
        uid: section.uid,
        target: section.target.clone(),
        local: section.local.unwrap_or(false),
    };
    let mut root = ScheduledNode::with_children(
        kind,
        Source::None,
        schedule_builder.build(),
        node.children.len(),
    );

    if let MatchTarget::SweepParameter(param_uid) = &section.target {
        // Matching a sweep parameter requires special handling as each case
        // maps to a specific iteration of a loop.

        // 1. Sort the cases according to the order of the sweep parameter values
        // 2. Handle each case and add it to the match node.
        for case_iteration in sort_match_cases_to_parameter(
            node,
            local_ctx
                .parameter_resolver()
                .try_resolve_parameter(param_uid)?,
        )? {
            let child = &node.children[case_iteration];
            let case = cast_case(&child.kind).unwrap();
            let kind = Kind::Case {
                uid: case.uid,
                state: case_iteration,
            };
            let mut case_node = ScheduledNode::with_children(
                kind,
                Source::None,
                ScheduleInfoBuilder::new()
                    .signals(case.reserved_signals.iter().copied().collect())
                    .section_timing_mode(case.section_timing_mode)
                    .build(),
                child.children.len(),
            );
            local_ctx.with_section(case.uid, case.section_timing_mode, |local| {
                build_children(&mut case_node, &child.children, ctx, local)
            })?;
            root.add_child(tiny_samples(0), case_node);
        }
    } else {
        for child in &node.children {
            let case =
                cast_case(&child.kind).ok_or_else(|| Error::new("Expected a case operation."))?;
            let kind = Kind::Case {
                uid: case.uid,
                state: case.state.try_into().map_err(|e| {
                    Error::new(format!(
                        "Invalid case state value '{}' for case uid '{}': {}",
                        case.state, case.uid.0, e
                    ))
                })?,
            };
            let mut case_node = ScheduledNode::with_children(
                kind,
                Source::None,
                ScheduleInfoBuilder::new()
                    .signals(case.reserved_signals.iter().copied().collect())
                    .section_timing_mode(case.section_timing_mode)
                    .build(),
                child.children.len(),
            );
            local_ctx.with_section(case.uid, case.section_timing_mode, |local| {
                build_children(&mut case_node, &child.children, ctx, local)
            })?;
            root.add_child(tiny_samples(0), case_node);
        }
    }
    Ok(root)
}

/// Builds the scheduled node of a match on a near-time swept parameter.
///
/// The parameter's value is fixed for the current near-time step, so exactly
/// one case is active. That case is scheduled as a plain section.
fn build_near_time_match<'a>(
    node: &'a ExperimentNode,
    match_: &MatchDsl,
    nt_value: NumericLiteral,
    ctx: &ExperimentContext<impl SignalInfo>,
    local_ctx: &mut LocalContext,
) -> Result<ScheduledNode<'a>> {
    let case_child = node
        .children
        .iter()
        .find(|child| cast_case(&child.kind).is_some_and(|case| case.state == nt_value))
        .ok_or_else(|| {
            Error::new(format!(
                "Match section '{}' has no case for near-time parameter value '{}'.",
                match_.uid.0, nt_value
            ))
        })?;
    let case = cast_case(&case_child.kind).expect("Case child verified above");

    let synthetic_section = SectionDsl {
        uid: case.uid,
        alignment: SectionAlignment::Left,
        length: None,
        play_after: match_.play_after.clone(),
        triggers: vec![],
        on_system_grid: false,
        section_timing_mode: local_ctx.section_timing_mode,
        reserved_signals: case.reserved_signals.clone(),
    };
    build_section(
        &synthetic_section,
        Source::None,
        &case_child.children,
        ctx,
        local_ctx,
    )
}

fn cast_case(kind: &Operation) -> Option<&CaseDsl> {
    if let Operation::Case(case) = kind {
        Some(case)
    } else {
        None
    }
}

fn try_cast_match(kind: &Operation) -> &MatchDsl {
    if let Operation::Match(match_) = kind {
        match_
    } else {
        panic!("Expected a match operation.");
    }
}

fn sort_match_cases_to_parameter(
    node: &ExperimentNode,
    sweep_parameter: &SweepParameter,
) -> Result<Vec<usize>> {
    let mut state_to_index: HashMap<NumericLiteral, usize> =
        HashMap::with_capacity(node.children.len());
    for (idx, child) in node.children.iter().enumerate() {
        let case = cast_case(&child.kind)
            .ok_or_else(|| Error::new("Expected a case operation as child of match."))?;
        state_to_index.insert(case.state.to_float(), idx);
    }

    let mut out = Vec::with_capacity(state_to_index.len());
    for sweep_value in sweep_parameter.values() {
        let target_idx = state_to_index.get(&sweep_value.to_float()).ok_or_else(|| {
            Error::new(format!(
                "Using a match statement for sweep parameter must cover all values.
        Match statement for parameter '{}' is missing a case for value '{}'.",
                sweep_parameter.uid.0, sweep_value,
            ))
        })?;
        out.push(*target_idx);
    }
    Ok(out)
}
