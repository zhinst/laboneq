// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroU32;

use itertools::Either;
use laboneq_dsl::ExperimentNode;
use laboneq_dsl::types::{HandleUid, MatchTarget, ParameterUid, PulseUid, SectionUid, SignalUid};
use laboneq_ir::IrKind;
use laboneq_units::tinysample::{TinySamples, tiny_samples};

use crate::RepetitionMode;
use crate::schedule_info::{Access, CoprocessorValue, ScheduleInfo};
use crate::signal_grids::SignalGrids;

/// A node of the scheduled tree, with its scheduling information and its children.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Node<'a> {
    pub kind: Kind,
    pub source: Source<'a>,
    pub length: Length,
    /// The scheduling information of a node. None for leaves.
    pub schedule: Option<Box<ScheduleInfo>>,
    pub children: Vec<NodeChild<'a>>,
}

impl<'a> Node<'a> {
    /// Creates a node of a kind that holds no children.
    pub(crate) fn childless(kind: Kind, source: Source<'a>, length: Length) -> Self {
        assert!(
            !kind.holds_children(),
            "Internal error: {kind:?} needs a schedule"
        );
        Self {
            kind,
            source,
            length,
            schedule: None,
            children: Vec::new(),
        }
    }

    /// Creates a node of a kind that holds children, with room for `capacity` of them.
    pub(crate) fn with_children(
        kind: Kind,
        source: Source<'a>,
        schedule: ScheduleInfo,
        capacity: usize,
    ) -> Self {
        assert!(
            kind.holds_children(),
            "Internal error: {kind:?} takes no schedule"
        );
        Self {
            kind,
            source,
            length: Length::Unknown,
            schedule: Some(Box::new(schedule)),
            children: Vec::with_capacity(capacity),
        }
    }

    /// Creates a childless node with the kiven ir_kind as its source.
    pub(crate) fn owned(kind: Kind, ir_kind: IrKind, length: Length) -> Self {
        Self::childless(kind, Source::Owned(Box::new(ir_kind)), length)
    }

    pub(crate) fn add_child(&mut self, offset: TinySamples, child: Node<'a>) {
        self.children.push(NodeChild {
            offset,
            node: child,
        });
    }

    /// Returns whether the node is of a kind that holds children, even if it holds none.
    pub(crate) fn holds_children(&self) -> bool {
        self.kind.holds_children()
    }

    /// Returns the scheduling information of a node that holds children.
    pub(crate) fn schedule(&self) -> &ScheduleInfo {
        self.schedule
            .as_deref()
            .unwrap_or_else(|| panic!("Internal error: {:?} has no schedule", self.kind))
    }

    /// Returns the scheduling information of a node that holds children.
    pub(crate) fn schedule_mut(&mut self) -> &mut ScheduleInfo {
        self.schedule
            .as_deref_mut()
            .unwrap_or_else(|| panic!("Internal error: {:?} has no schedule", self.kind))
    }

    /// Returns the grid that the node starts on.
    pub(crate) fn grid(&self, grids: &SignalGrids) -> TinySamples {
        match &self.schedule {
            Some(schedule) => schedule.grid,
            None => self.kind.grid(grids),
        }
    }

    /// Returns the signals that the node occupies.
    pub(crate) fn signals(&self) -> impl Iterator<Item = SignalUid> + '_ {
        match &self.schedule {
            Some(schedule) => Either::Left(schedule.signals.iter().copied()),
            None => Either::Right(self.kind.signals().iter().copied()),
        }
    }

    /// Returns the coprocessor values that the node accesses, and how.
    pub(crate) fn accesses(&self) -> impl Iterator<Item = (CoprocessorValue, Access)> + '_ {
        match &self.schedule {
            Some(schedule) => Either::Left(
                schedule
                    .accesses
                    .iter()
                    .map(|(&value, &access)| (value, access)),
            ),
            None => Either::Right(self.kind.access().into_iter()),
        }
    }

    /// Returns the grid of the node within a compressed loop.
    pub(crate) fn compressed_loop_grid(&self) -> TinySamples {
        match &self.schedule {
            Some(schedule) => schedule.compressed_loop_grid,
            None => tiny_samples(1),
        }
    }

    /// Returns the sections that the node plays after.
    pub(crate) fn play_after(&self) -> &[SectionUid] {
        match &self.schedule {
            Some(schedule) => &schedule.play_after,
            None => &[],
        }
    }

    /// Returns the length of the node.
    pub(crate) fn length(&self) -> TinySamples {
        self.try_length().expect("Expected node to have length")
    }

    /// Returns the length of the node, if it is known.
    pub(crate) fn try_length(&self) -> Option<TinySamples> {
        self.length.known()
    }

    pub(crate) fn resolve_length(&mut self, length: TinySamples) {
        self.length = Length::Known(length);
    }

    /// Takes the children of the node, leaving it with an empty children vector.
    pub(crate) fn take_children(&mut self) -> Vec<NodeChild<'a>> {
        std::mem::take(&mut self.children)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeChild<'a> {
    pub offset: TinySamples,
    pub node: Node<'a>,
}

/// The length of a node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Length {
    Known(TinySamples),
    /// Set by a swept parameter.
    Param(ParameterUid),
    Unknown,
}

impl Length {
    pub(crate) fn known(self) -> Option<TinySamples> {
        match self {
            Self::Known(length) => Some(length),
            Self::Param(_) | Self::Unknown => None,
        }
    }
}

/// The kind of a scheduled node, holding what scheduling needs to know about it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kind {
    Root,
    Loop {
        uid: SectionUid,
        iterations: NonZeroU32,
        compressed: bool,
        /// The sweep parameters of the loop.
        parameters: Vec<ParameterUid>,
        /// Whether each iteration resets the oscillator phase.
        reset_oscillator_phase: bool,
        repetition_mode: Option<RepetitionMode>,
    },
    LoopIteration,
    Preamble,
    Section {
        uid: SectionUid,
        has_triggers: bool,
        /// Whether the section is aligned to the system grid.
        on_system_grid: bool,
    },
    Match {
        uid: SectionUid,
        target: MatchTarget,
        local: bool,
    },
    Case {
        uid: SectionUid,
        state: usize,
    },
    PlayPulse {
        signal: SignalUid,
        /// The pulse, if the experiment updates it, so that playing it reads its value.
        read_pulse: Option<PulseUid>,
    },
    ChangeOscillatorPhase {
        signal: SignalUid,
    },
    Acquire {
        signal: SignalUid,
        handle: HandleUid,
    },
    Delay {
        signal: SignalUid,
    },
    ClearPrecompensation {
        signal: SignalUid,
    },
    InitialOscillatorFrequency {
        signals: Box<[SignalUid]>,
    },
    SetOscillatorFrequency {
        signals: Box<[SignalUid]>,
    },
    PpcStep {
        signal: SignalUid,
    },
    ResetOscillatorPhase {
        signals: Box<[SignalUid]>,
        /// 1 without hardware oscillators, otherwise the system grid aligned to their local
        /// oscillators.
        grid: TinySamples,
    },
    MarkStale {
        target: CoprocessorValue,
    },
    Expect {
        value: CoprocessorValue,
    },
}

impl Kind {
    /// Returns whether a node of this kind holds children.
    pub(crate) fn holds_children(&self) -> bool {
        match self {
            Self::Root
            | Self::Loop { .. }
            | Self::LoopIteration
            | Self::Preamble
            | Self::Section { .. }
            | Self::Match { .. }
            | Self::Case { .. } => true,
            Self::PlayPulse { .. }
            | Self::ChangeOscillatorPhase { .. }
            | Self::Acquire { .. }
            | Self::Delay { .. }
            | Self::ClearPrecompensation { .. }
            | Self::InitialOscillatorFrequency { .. }
            | Self::SetOscillatorFrequency { .. }
            | Self::PpcStep { .. }
            | Self::ResetOscillatorPhase { .. }
            | Self::MarkStale { .. }
            | Self::Expect { .. } => false,
        }
    }

    /// Returns the UID of a loop, section, match or case.
    pub(crate) fn section_uid(&self) -> Option<SectionUid> {
        match self {
            Self::Loop { uid, .. }
            | Self::Section { uid, .. }
            | Self::Match { uid, .. }
            | Self::Case { uid, .. } => Some(*uid),
            Self::Root
            | Self::LoopIteration
            | Self::Preamble
            | Self::PlayPulse { .. }
            | Self::ChangeOscillatorPhase { .. }
            | Self::Acquire { .. }
            | Self::Delay { .. }
            | Self::ClearPrecompensation { .. }
            | Self::InitialOscillatorFrequency { .. }
            | Self::SetOscillatorFrequency { .. }
            | Self::PpcStep { .. }
            | Self::ResetOscillatorPhase { .. }
            | Self::MarkStale { .. }
            | Self::Expect { .. } => None,
        }
    }

    /// Returns the signals that a node of this kind occupies, for a kind that holds no
    /// children.
    pub(crate) fn signals(&self) -> &[SignalUid] {
        match self {
            Self::PlayPulse { signal, .. }
            | Self::ChangeOscillatorPhase { signal }
            | Self::Acquire { signal, .. }
            | Self::Delay { signal }
            | Self::ClearPrecompensation { signal }
            | Self::PpcStep { signal, .. } => std::slice::from_ref(signal),
            Self::InitialOscillatorFrequency { signals }
            | Self::SetOscillatorFrequency { signals } => signals,
            Self::ResetOscillatorPhase { signals, .. } => signals,
            Self::MarkStale { .. } | Self::Expect { .. } => &[],
            Self::Root
            | Self::Loop { .. }
            | Self::LoopIteration
            | Self::Preamble
            | Self::Section { .. }
            | Self::Match { .. }
            | Self::Case { .. } => panic!("Internal error: {self:?} holds children"),
        }
    }

    /// Returns the grid that a node of this kind starts on, for a kind that holds no children.
    pub(crate) fn grid(&self, grids: &SignalGrids) -> TinySamples {
        match self {
            Self::PlayPulse { signal, .. }
            | Self::ChangeOscillatorPhase { signal }
            | Self::Acquire { signal, .. }
            | Self::Delay { signal }
            | Self::ClearPrecompensation { signal } => grids.of(signal).0,
            Self::InitialOscillatorFrequency { .. } | Self::SetOscillatorFrequency { .. } => {
                grids.system_grid()
            }
            Self::ResetOscillatorPhase { grid, .. } => *grid,
            Self::PpcStep { .. } | Self::MarkStale { .. } | Self::Expect { .. } => tiny_samples(1),
            Self::Root
            | Self::Loop { .. }
            | Self::LoopIteration
            | Self::Preamble
            | Self::Section { .. }
            | Self::Match { .. }
            | Self::Case { .. } => panic!("Internal error: {self:?} holds children"),
        }
    }

    /// Returns the coprocessor value that a node of this kind accesses, and how, for a kind
    /// that holds no children.
    pub(crate) fn access(&self) -> Option<(CoprocessorValue, Access)> {
        match self {
            Self::PlayPulse {
                read_pulse: Some(pulse),
                ..
            } => Some((CoprocessorValue::Pulse(*pulse), Access::Read)),
            Self::MarkStale { target } => Some((*target, Access::Write)),
            Self::Expect { value } => Some((*value, Access::Read)),
            Self::PlayPulse {
                read_pulse: None, ..
            }
            | Self::ChangeOscillatorPhase { .. }
            | Self::Acquire { .. }
            | Self::Delay { .. }
            | Self::ClearPrecompensation { .. }
            | Self::InitialOscillatorFrequency { .. }
            | Self::SetOscillatorFrequency { .. }
            | Self::PpcStep { .. }
            | Self::ResetOscillatorPhase { .. } => None,
            Self::Root
            | Self::Loop { .. }
            | Self::LoopIteration
            | Self::Preamble
            | Self::Section { .. }
            | Self::Match { .. }
            | Self::Case { .. } => panic!("Internal error: {self:?} holds children"),
        }
    }
}

/// What backs a node, beyond its kind.
#[derive(Debug, Clone)]
pub(crate) enum Source<'a> {
    /// The experiment node that the node is built from, as the user defined it.
    Dsl(&'a ExperimentNode),
    /// The details of a node that the scheduler creates itself, such as the initial
    /// oscillator frequencies, the frequency and PPC steps of a preamble, and the phase
    /// resets.
    Owned(Box<IrKind>),
    /// Nothing: the kind holds all there is to the node, such as for the root, a loop
    /// iteration or a delay.
    None,
}

impl PartialEq for Source<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Dsl(a), Self::Dsl(b)) => std::ptr::eq(*a, *b),
            (Self::Owned(a), Self::Owned(b)) => a == b,
            (Self::None, Self::None) => true,
            _ => false,
        }
    }
}

#[cfg(test)]
/// Helper macro to build scheduled trees of nodes that hold children, without a source
///
/// TODO: Add scheduled information support. Currently only offset is supported.
///
/// ```
/// use crate::scheduled_node::{Kind, node_structure};
///
/// let root = Kind::Root;
/// let tree = node_structure!(
///     root,
///     [
///         (0, root, []),
///         (16, root, [
///             (0, root, []),
///         ])
///     ]
/// );
/// ```
macro_rules! node_structure {
        ($kind:expr, []) => {
            $crate::ScheduledNode::with_children($kind.clone(), $crate::scheduled_node::Source::None, $crate::schedule_info::ScheduleInfoBuilder::default().build(), 0)
        };
        ($kind:expr, [ $( ($offset:expr, $child:expr, $subtree:tt) ),* $(,)? ]) => {{
            let mut node = $crate::ScheduledNode::with_children($kind.clone(), $crate::scheduled_node::Source::None, $crate::schedule_info::ScheduleInfoBuilder::default().build(), 0);
            $(
                let child = self::node_structure!($child, $subtree);
                node.add_child($offset.into(), child);
            )*
            node
        }};
    }
#[cfg(test)]
pub(crate) use node_structure;

#[cfg(test)]
mod tests {
    use laboneq_units::tinysample::tiny_samples;

    use super::*;
    use crate::scheduled_node::node_structure;

    const ROOT: Kind = Kind::Root;

    #[test]
    fn test_node_structure_macro() {
        let root = node_structure!(ROOT, [(10, ROOT, [(0, ROOT, []),])]);

        // Test root
        assert_eq!(root.children.len(), 1);
        assert_eq!(root.kind, ROOT);

        // Test children of root
        let node0_children = root.children;
        assert_eq!(node0_children.len(), 1);
        let node1 = &node0_children[0];
        assert_eq!(node1.node.kind, ROOT);
        assert_eq!(node1.offset, tiny_samples(10));

        // Test nested child
        let node2 = &node1.node.children[0];
        assert_eq!(node2.offset, tiny_samples(0));
        assert_eq!(node2.node.kind, ROOT);
    }
}
