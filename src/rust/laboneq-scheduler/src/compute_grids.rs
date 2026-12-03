// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use laboneq_dsl::types::{HandleUid, SignalUid};
use laboneq_ir::MatchTarget;
use laboneq_units::tinysample::{TinySamples, tiny_samples};

use crate::ScheduledNode;
use crate::scheduled_node::Kind;
use crate::signal_grids::SignalGrids;
use crate::utils::lcm;

/// Grid size for local feedback
const LOCAL_FEEDBACK_GRID_SAMPLES: i64 = 8;

/// Grid size for global feedback
const GLOBAL_FEEDBACK_GRID_SAMPLES: i64 = 200;

/// Writes the grid and the compressed loop grid of every node that can hold children.
///
/// A node's grid is the LCM of its own grid and its children's grids. A node with an
/// acquisition among its children also takes the sequencer grid of its signals.
/// Leaves keep the grids they were built with.
///
/// Expects the signals of every node to be collected, and the acquisitions of each
/// matched handle to precede the match.
pub(crate) fn compute_grids(root: &mut ScheduledNode, grids: &SignalGrids) {
    let mut acquired = HashMap::new();
    visit(root, grids, &mut acquired);
}

/// Computes the grids of `node` and its descendants, recording the signal of each
/// acquisition in program order.
fn visit(
    node: &mut ScheduledNode,
    grids: &SignalGrids,
    acquired: &mut HashMap<HandleUid, SignalUid>,
) {
    if let Kind::Acquire { signal, handle } = node.kind {
        acquired.insert(handle, signal);
    }
    if !node.holds_children() {
        return;
    }
    let mut grid = own_grid(node, grids).value();
    let mut compressed_loop_grid = own_compressed_loop_grid(&node.kind, grids, acquired).value();
    let mut has_acquire = false;
    for child in node.children.iter_mut() {
        visit(&mut child.node, grids, acquired);
        grid = lcm(grid, child.node.grid(grids).value());
        compressed_loop_grid = lcm(
            compressed_loop_grid,
            child.node.compressed_loop_grid().value(),
        );
        has_acquire |= matches!(child.node.kind, Kind::Acquire { .. });
    }
    if has_acquire {
        grid = lcm(grid, grids.lcm_of(&node.schedule().signals).1.value());
    }
    node.schedule_mut().grid = grid.into();
    node.schedule_mut().compressed_loop_grid = compressed_loop_grid.into();
}

/// Returns the grid that `node` requires by itself, before its children.
fn own_grid(node: &ScheduledNode, grids: &SignalGrids) -> TinySamples {
    let system_grid = grids.system_grid().value();
    let (signals_grid, sequencer_grid) = grids.lcm_of(&node.schedule().signals);
    let (signals_grid, sequencer_grid) = (signals_grid.value(), sequencer_grid.value());
    let grid = match &node.kind {
        Kind::Root | Kind::Loop { .. } | Kind::Preamble => 1,
        Kind::Section {
            has_triggers,
            on_system_grid,
            ..
        } => {
            let mut grid = signals_grid;
            if *has_triggers {
                grid = lcm(grid, sequencer_grid);
            }
            if *on_system_grid {
                grid = lcm(grid, system_grid);
            }
            grid
        }
        // TODO: We might want to relax this in the future.
        Kind::LoopIteration => lcm(signals_grid, system_grid),
        Kind::Match { target, .. } => match target {
            MatchTarget::SweepParameter(_) => signals_grid,
            _ => system_grid,
        },
        Kind::Case { .. } => signals_grid,
        kind => panic!("Internal error: {kind:?} holds no children"),
    };
    tiny_samples(grid)
}

/// Returns the compressed loop grid that a node of `kind` requires by itself.
///
/// A match on a handle needs the feedback grid of the signal that acquired the handle.
fn own_compressed_loop_grid(
    kind: &Kind,
    grids: &SignalGrids,
    acquired: &HashMap<HandleUid, SignalUid>,
) -> TinySamples {
    if let Kind::Match {
        target: MatchTarget::Handle(handle),
        local,
        ..
    } = kind
        && let Some(signal) = acquired.get(handle)
    {
        // TODO (PW) is this correct? should it not be 100 ns regardless of the sampling rate?
        let samples = if *local {
            LOCAL_FEEDBACK_GRID_SAMPLES
        } else {
            GLOBAL_FEEDBACK_GRID_SAMPLES
        };
        tiny_samples(samples * grids.of(signal).0.value())
    } else {
        tiny_samples(1)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::schedule_info::ScheduleInfoBuilder;
    use crate::scheduled_node::{Length, Source};
    use crate::utils::SignalGridInfo;

    /// HDAWG at 2.4 GS/s: 1500 tinysamples per sample, 24000 per sequencer cycle.
    const HD: (f64, u16) = (2.4e9, 16);
    /// UHFQA at 1.8 GS/s: 2000 tinysamples per sample, 16000 per sequencer cycle.
    const QA: (f64, u16) = (1.8e9, 8);
    /// SHFSG at 2.0 GS/s: 1800 tinysamples per sample, 28800 per sequencer cycle.
    const SG: (f64, u16) = (2.0e9, 16);

    struct TestSignal {
        uid: SignalUid,
        sampling_rate: f64,
        sequencer_rate: f64,
    }

    impl TestSignal {
        fn new(uid: u32, (sampling_rate, sample_multiple): (f64, u16)) -> Self {
            Self {
                uid: uid.into(),
                sampling_rate,
                sequencer_rate: sampling_rate / sample_multiple as f64,
            }
        }
    }

    impl SignalGridInfo for TestSignal {
        fn uid(&self) -> SignalUid {
            self.uid
        }

        fn sampling_rate(&self) -> f64 {
            self.sampling_rate
        }

        fn sequencer_rate(&self) -> f64 {
            self.sequencer_rate
        }
    }

    /// Builds a section with a delay on each of `delays` and a trigger on each of `triggers`,
    /// with its signals collected.
    fn section(
        delays: &[&TestSignal],
        triggers: &[&TestSignal],
        on_system_grid: bool,
    ) -> ScheduledNode<'static> {
        let kind = Kind::Section {
            uid: 100.into(),
            has_triggers: !triggers.is_empty(),
            on_system_grid,
        };
        let signals = delays.iter().chain(triggers).map(|signal| signal.uid);
        let mut section = ScheduledNode::with_children(
            kind,
            Source::None,
            ScheduleInfoBuilder::new()
                .signals(signals.collect())
                .build(),
            delays.len(),
        );
        for signal in delays {
            section.add_child(
                tiny_samples(0),
                ScheduledNode::childless(
                    Kind::Delay { signal: signal.uid },
                    Source::None,
                    Length::Known(tiny_samples(0)),
                ),
            );
        }
        section
    }

    fn grid_of(mut node: ScheduledNode, grids: &SignalGrids) -> TinySamples {
        compute_grids(&mut node, grids);
        node.schedule().grid
    }

    #[test]
    fn grid_of_single_signal_is_its_sample_grid() {
        let hd = TestSignal::new(0, HD);
        let grids = SignalGrids::new([&hd].into_iter()).unwrap();
        let section = section(&[&hd], &[], false);
        assert_eq!(grid_of(section, &grids), tiny_samples(1500));
    }

    #[test]
    fn differing_sample_grids_escalate_to_their_lcm_only() {
        // Timing rule 4: the section grid is the LCM of the contained signals' grids.
        // It must not be escalated all the way to the sequencer grid (QRL-871).
        let (hd, qa) = (TestSignal::new(0, HD), TestSignal::new(1, QA));
        let grids = SignalGrids::new([&hd, &qa].into_iter()).unwrap();
        let section = section(&[&hd, &qa], &[], false);
        assert_eq!(grid_of(section, &grids), tiny_samples(6000)); // lcm(1500, 2000)
    }

    #[test]
    fn system_level_features_escalate_to_sequencer_and_system_grid() {
        // We test the general case, where the system grid is coarser than the
        // signals' sequencer grids, as happens when the experiment holds
        // further signals.
        let (hd, qa, sg) = (
            TestSignal::new(0, HD),
            TestSignal::new(1, QA),
            TestSignal::new(2, SG),
        );
        let grids = SignalGrids::new([&hd, &qa, &sg].into_iter()).unwrap();
        let system_grid = tiny_samples(3 * 48000); // lcm(24000, 16000, 28800)
        assert_eq!(grids.system_grid(), system_grid);

        let triggered = section(&[&hd], &[&qa], false);
        assert_eq!(grid_of(triggered, &grids), tiny_samples(48000)); // lcm(24000, 16000)

        let on_system_grid = section(&[&hd, &qa], &[], true);
        assert_eq!(grid_of(on_system_grid, &grids), system_grid);

        let both = section(&[&hd], &[&qa], true);
        assert_eq!(grid_of(both, &grids), system_grid); // 48000 divides the system grid
    }

    #[test]
    fn grid_of_no_signals_is_trivial() {
        let no_signals: Vec<TestSignal> = vec![];
        let grids = SignalGrids::new(no_signals.iter()).unwrap();
        let section = section(&[], &[], false);
        assert_eq!(grid_of(section, &grids), tiny_samples(1));
    }

    #[test]
    fn acquisition_escalates_its_parent_to_the_sequencer_grid() {
        let qa = TestSignal::new(0, QA);
        let grids = SignalGrids::new([&qa].into_iter()).unwrap();
        let acquire = ScheduledNode::childless(
            Kind::Acquire {
                signal: qa.uid,
                handle: 1.into(),
            },
            Source::None,
            Length::Known(tiny_samples(0)),
        );
        let mut section = section(&[], &[], false);
        section.add_child(tiny_samples(0), acquire);
        section.schedule_mut().signals.insert(qa.uid);
        assert_eq!(grid_of(section, &grids), tiny_samples(16000));
    }

    #[test]
    fn match_on_handle_takes_the_feedback_grid_of_the_acquiring_signal() {
        let qa = TestSignal::new(0, QA);
        let grids = SignalGrids::new([&qa].into_iter()).unwrap();
        let mut root = ScheduledNode::with_children(
            Kind::Root,
            Source::None,
            ScheduleInfoBuilder::new().build(),
            3,
        );
        let mut acquiring = section(&[], &[], false);
        acquiring.add_child(
            tiny_samples(0),
            ScheduledNode::childless(
                Kind::Acquire {
                    signal: qa.uid,
                    handle: 1.into(),
                },
                Source::None,
                Length::Known(tiny_samples(0)),
            ),
        );
        root.add_child(tiny_samples(0), acquiring);
        for local in [true, false] {
            let match_ = ScheduledNode::with_children(
                Kind::Match {
                    uid: 2.into(),
                    target: MatchTarget::Handle(1.into()),
                    local,
                },
                Source::None,
                ScheduleInfoBuilder::new()
                    .signals(HashSet::from([qa.uid]))
                    .build(),
                0,
            );
            root.add_child(tiny_samples(0), match_);
        }

        compute_grids(&mut root, &grids);
        let compressed_loop_grids: Vec<_> = root.children[1..]
            .iter()
            .map(|child| child.node.schedule().compressed_loop_grid)
            .collect();
        assert_eq!(
            compressed_loop_grids,
            [tiny_samples(8 * 2000), tiny_samples(200 * 2000)]
        );
        assert_eq!(
            root.schedule().compressed_loop_grid,
            tiny_samples(200 * 2000)
        );
    }
}
