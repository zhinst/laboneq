// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use laboneq_dsl::ExperimentNode;
use laboneq_dsl::operation::{MarkStaleTarget, Operation};
use laboneq_dsl::types::PulseUid;

/// Returns the pulses targeted by `mark_stale` operations below `root`.
pub fn collect_updated_pulses(root: &ExperimentNode) -> HashSet<PulseUid> {
    let mut pulses = HashSet::new();
    collect_updated_pulses_impl(root, &mut pulses);
    pulses
}

fn collect_updated_pulses_impl(node: &ExperimentNode, pulses: &mut HashSet<PulseUid>) {
    if let Operation::MarkStale(mark_stale) = &node.kind
        && let MarkStaleTarget::Pulse(pulse) = mark_stale.target
    {
        pulses.insert(pulse);
    }
    for child in &node.children {
        collect_updated_pulses_impl(child, pulses);
    }
}
