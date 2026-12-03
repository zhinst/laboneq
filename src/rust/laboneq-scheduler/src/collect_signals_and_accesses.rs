// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use crate::ScheduledNode;

/// Collects the signals and the accesses of every node: its own plus those of its children.
pub(crate) fn collect_signals_and_accesses(node: &mut ScheduledNode) {
    let ScheduledNode {
        schedule: Some(schedule),
        children,
        ..
    } = node
    else {
        panic!("Internal error: Node without a schedule");
    };
    for child in children.iter_mut() {
        if child.node.holds_children() {
            collect_signals_and_accesses(&mut child.node);
        }
        schedule.signals.extend(child.node.signals());
        schedule.merge_accesses(child.node.accesses());
    }
}
