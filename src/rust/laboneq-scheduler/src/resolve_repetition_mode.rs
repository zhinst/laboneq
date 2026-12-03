// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use laboneq_dsl::types::SectionUid;

use crate::ScheduledNode;
use crate::error::{Error, Result};
use crate::schedule_info::RepetitionMode;
use crate::scheduled_node::Kind;

/// Assign the repetition mode to the loop that corresponds to the "shot boundary".
///
/// If a node has a repetition mode other than `Fastest`, it ensures that the loop chain is linear
/// and assigns the repetition mode to the innermost sweep loop found in its children.
pub(crate) fn resolve_repetition_mode(node: &mut ScheduledNode) -> Result<()> {
    if let Kind::Loop {
        repetition_mode: Some(repetition_mode),
        ..
    } = node.kind
    {
        if repetition_mode != RepetitionMode::Fastest {
            let mut innermost_loop = None;
            for child in node.children.iter_mut() {
                innermost_loop = find_innermost_sweep(&mut child.node)?;
            }
            if let Some(innermost) = innermost_loop {
                // Move repetition mode to innermost sweep loop
                *innermost = Some(repetition_mode);
                if let Kind::Loop {
                    repetition_mode, ..
                } = &mut node.kind
                {
                    *repetition_mode = None;
                }
                ensure_linear_chain_until_shot_loop(node, None)?;
            }
        }
        // Nothing to do here
        return Ok(());
    }
    for child in node.children.iter_mut() {
        resolve_repetition_mode(&mut child.node)?;
    }
    Ok(())
}

/// Find the innermost sweep loops in the scheduled node tree.
fn find_innermost_sweep<'a>(
    node: &'a mut ScheduledNode<'_>,
) -> Result<Option<&'a mut Option<RepetitionMode>>> {
    let mut innermost_sweep = None;
    let ScheduledNode { kind, children, .. } = node;
    if let Kind::Loop {
        repetition_mode, ..
    } = kind
    {
        innermost_sweep = Some(repetition_mode);
    }
    for child in children.iter_mut() {
        if let Some(innermost) = find_innermost_sweep(&mut child.node)? {
            innermost_sweep = Some(innermost);
        }
    }
    Ok(innermost_sweep)
}

/// Ensure the section chain is linear until the shot loop.
///
/// A linear chain means that there is at most one section or sweep loop at each level
/// until the shot loop is reached. If multiple sections or sweeps are found, an error is returned.
fn ensure_linear_chain_until_shot_loop(
    node: &ScheduledNode,
    mut parent_uid: Option<SectionUid>,
) -> Result<()> {
    if let Some(uid) = node.kind.section_uid() {
        parent_uid = Some(uid);
    }
    let mut node_count = 0;
    for child in node.children.iter() {
        let mut shot_loop_found = false;
        match &child.node.kind {
            Kind::Loop { .. } => {
                node_count += 1;
                // We have reached the shot loop, stop skip children
                shot_loop_found = matches!(
                    child.node.kind,
                    Kind::Loop {
                        repetition_mode: Some(_),
                        ..
                    }
                );
            }
            // Skip preamble nodes
            Kind::Preamble => {}
            _ => {
                node_count += 1;
            }
        }
        // Recurse into child nodes if shot loop not found
        if !shot_loop_found {
            ensure_linear_chain_until_shot_loop(&child.node, parent_uid)?;
        }
    }
    if node_count > 1 {
        let msg = format!(
            "Mixing both sections and sweeps or multiple sweeps in '{}' is not permitted unless the repetition mode is set to 'fastest'. \
            Use only either sections or a single sweep.",
            parent_uid.unwrap().0,
        );
        return Err(Error::new(msg));
    }
    Ok(())
}
