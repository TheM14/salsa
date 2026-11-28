//! Speaker layout tables.

use crate::speaker::SpeakerChannel;

use crate::layouts::LAYOUTS;

/// Maximum number of render points in one region.
pub const MAX_POINTS: usize = 15;
/// Maximum number of axis groups per axis.
pub const MAX_GROUPS: usize = 4;
/// Maximum number of supported output channels.
pub const MAX_CHANNELS: usize = 16;

/// One speaker position in Q15 coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakerPoint {
    pub coordinate_q15: [u16; 3],
    pub speaker_id: u8,
}

/// A mono or stereo speaker group on one panning axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisGroup {
    pub size: u8,
    pub indices: [u8; 3],
}

/// Panning geometry for one elevation region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionGeometry {
    pub point_count: u8,
    pub mode: u8,
    pub axis0_group_count: u8,
    pub axis1_group_count: u8,
    pub points: [SpeakerPoint; MAX_POINTS],
    pub axis0_groups: [AxisGroup; MAX_GROUPS],
    pub axis1_groups: [AxisGroup; MAX_GROUPS],
}

/// A standard speaker layout and its renderer geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakerLayout {
    pub name: &'static str,
    pub out_ch_config: u8,
    pub speaker_bitfield: u32,
    pub channel_count: u8,
    /// PCM output slot -> internal speaker id, in GStreamer channel order.
    pub internal_for_output_slot: [u8; 16],
    /// Speaker labels indexed by internal geometry id, not PCM output slot.
    pub channels: &'static [SpeakerChannel],
    pub regions: [RegionGeometry; 7],
}

impl SpeakerLayout {
    pub fn channel_count(&self) -> usize {
        usize::from(self.channel_count)
    }

    pub fn has_lfe(&self) -> bool {
        self.speaker_bitfield & 0x4 != 0
    }

    /// Ls/Rs/Lrs/Rrs, the labels the OAMD trim configuration index counts.
    pub fn surround_channels(&self) -> u32 {
        self.channels
            .iter()
            .filter(|channel| {
                matches!(
                    channel,
                    SpeakerChannel::LeftSurround
                        | SpeakerChannel::RightSurround
                        | SpeakerChannel::LeftRearSurround
                        | SpeakerChannel::RightRearSurround
                )
            })
            .count() as u32
    }

    /// Ltf/Rtf/Ltm/Rtm/Ltr/Rtr, the labels the OAMD trim configuration index
    /// counts.
    pub fn height_channels(&self) -> u32 {
        self.channels
            .iter()
            .filter(|channel| {
                matches!(
                    channel,
                    SpeakerChannel::TopFrontLeft
                        | SpeakerChannel::TopFrontRight
                        | SpeakerChannel::TopSideLeft
                        | SpeakerChannel::TopSideRight
                        | SpeakerChannel::TopBackLeft
                        | SpeakerChannel::TopBackRight
                )
            })
            .count() as u32
    }

    /// One of the eight layouts that carry OAMD trim and front-back balance
    /// semantics; wider layouts leave the programme untrimmed. 6.0 carries trim
    /// because its four surround labels put it in the same trim class as 7.1.
    pub fn carries_trim(&self) -> bool {
        matches!(
            self.name,
            "2.0" | "3.1" | "4.0" | "5.1" | "7.1" | "5.1.2" | "5.1.4" | "6.0"
        )
    }

    /// Speaker labels in PCM output order.
    pub fn output_channels(&self) -> impl Iterator<Item = SpeakerChannel> + '_ {
        self.internal_for_output_slot[..self.channel_count()]
            .iter()
            .map(|index| self.channels[usize::from(*index)])
    }

    /// Output speaker geometry, independent of source bed coordinates.
    pub fn speaker_position_q15(&self, channel: SpeakerChannel) -> Option<[u16; 3]> {
        let internal = self
            .channels
            .iter()
            .position(|candidate| *candidate == channel)?;
        let region = &self.regions[0];
        region.points[..usize::from(region.point_count)]
            .iter()
            .find(|point| usize::from(point.speaker_id) == internal)
            .map(|point| point.coordinate_q15)
    }

    /// Index of `channel` in PCM output order.
    pub fn standard_index(&self, channel: SpeakerChannel) -> Option<usize> {
        self.output_channels()
            .position(|candidate| candidate == channel)
    }
}

/// All supported layouts.
pub fn layouts() -> &'static [SpeakerLayout] {
    &LAYOUTS
}

pub fn layout_by_name(name: &str) -> Option<&'static SpeakerLayout> {
    LAYOUTS.iter().find(|layout| layout.name == name)
}

pub fn layout_by_out_ch_config(config: u8) -> Option<&'static SpeakerLayout> {
    LAYOUTS.iter().find(|layout| layout.out_ch_config == config)
}

pub fn layout_by_speaker_bitfield(bitfield: u32) -> Option<&'static SpeakerLayout> {
    LAYOUTS
        .iter()
        .find(|layout| layout.speaker_bitfield == bitfield)
}

pub fn layout_by_channel_count(count: usize) -> Option<&'static SpeakerLayout> {
    LAYOUTS
        .iter()
        .find(|layout| layout.channel_count() == count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_every_layout() {
        let names: Vec<&str> = layouts().iter().map(|layout| layout.name).collect();
        assert_eq!(
            names,
            vec![
                "2.0", "3.1", "4.0", "5.1", "7.1", "5.1.2", "5.1.4", "7.1.2", "7.1.4", "9.1.4",
                "9.1.6", "6.0"
            ]
        );
    }

    #[test]
    fn channel_counts_match_the_table() {
        let expected = [2, 4, 4, 6, 8, 8, 10, 10, 12, 14, 16, 6];
        for (layout, count) in layouts().iter().zip(expected) {
            assert_eq!(layout.channel_count(), count, "{}", layout.name);
            assert_eq!(layout.channels.len(), count, "{}", layout.name);
        }
    }

    #[test]
    fn lookups_are_consistent() {
        for layout in layouts() {
            assert_eq!(layout_by_name(layout.name), Some(layout));
            // 255 marks a layout without a unique output configuration (4.0 and
            // 6.0 share it), so it is not a lookup key.
            if layout.out_ch_config != 255 {
                assert_eq!(
                    layout_by_out_ch_config(layout.out_ch_config),
                    Some(layout),
                    "{}",
                    layout.name
                );
            }
            assert_eq!(
                layout_by_speaker_bitfield(layout.speaker_bitfield),
                Some(layout),
                "{}",
                layout.name
            );
        }
    }

    #[test]
    fn internal_channel_orders_match_the_table() {
        assert_eq!(
            layout_by_name("7.1.4").unwrap().channels,
            &[
                SpeakerChannel::Left,
                SpeakerChannel::Right,
                SpeakerChannel::Center,
                SpeakerChannel::Lfe,
                SpeakerChannel::LeftSurround,
                SpeakerChannel::RightSurround,
                SpeakerChannel::LeftRearSurround,
                SpeakerChannel::RightRearSurround,
                SpeakerChannel::TopFrontLeft,
                SpeakerChannel::TopFrontRight,
                SpeakerChannel::TopBackLeft,
                SpeakerChannel::TopBackRight,
            ]
        );
        assert_eq!(
            layout_by_name("4.0").unwrap().channels,
            &[
                SpeakerChannel::Left,
                SpeakerChannel::Right,
                SpeakerChannel::LeftRearSurround,
                SpeakerChannel::RightRearSurround,
            ]
        );
    }

    #[test]
    fn output_order_places_rears_before_sides_and_wides_after_heights() {
        use SpeakerChannel::*;
        let layout = layout_by_name("9.1.6").unwrap();
        assert_eq!(
            layout.output_channels().collect::<Vec<_>>(),
            [
                Left,
                Right,
                Center,
                Lfe,
                LeftRearSurround,
                RightRearSurround,
                LeftSurround,
                RightSurround,
                TopFrontLeft,
                TopFrontRight,
                TopBackLeft,
                TopBackRight,
                TopSideLeft,
                TopSideRight,
                LeftWide,
                RightWide,
            ]
        );
        for layout in layouts() {
            for (index, channel) in layout.output_channels().enumerate() {
                assert_eq!(layout.standard_index(channel), Some(index));
                assert_eq!(
                    layout.speaker_position_q15(channel).is_some(),
                    !channel.is_lfe()
                );
            }
        }
    }

    #[test]
    fn six_point_zero_lists_its_four_surrounds_without_lfe_or_height() {
        let layout = layout_by_name("6.0").unwrap();
        assert_eq!(layout.channel_count(), 6);
        assert!(!layout.has_lfe());
        assert_eq!(layout.surround_channels(), 4);
        assert_eq!(layout.height_channels(), 0);
        assert!(layout.carries_trim());
        // GStreamer places the rear pair before the side pair, so the PCM order
        // is L R Lrs Rrs Ls Rs even though the table stores Ls/Rs first.
        let output: Vec<SpeakerChannel> = layout.output_channels().collect();
        assert_eq!(
            output,
            [
                SpeakerChannel::Left,
                SpeakerChannel::Right,
                SpeakerChannel::LeftRearSurround,
                SpeakerChannel::RightRearSurround,
                SpeakerChannel::LeftSurround,
                SpeakerChannel::RightSurround,
            ]
        );
        let rear = output
            .iter()
            .position(|channel| *channel == SpeakerChannel::LeftRearSurround)
            .unwrap();
        let side = output
            .iter()
            .position(|channel| *channel == SpeakerChannel::LeftSurround)
            .unwrap();
        assert!(rear < side, "rears must precede sides");
        let seven = layout_by_name("7.1").unwrap();
        assert_eq!(
            output[2..],
            seven.output_channels().collect::<Vec<_>>()[4..8],
            "the surround block must match 7.1"
        );
    }

    #[test]
    fn names_and_members_come_from_the_ir_layout_table() {
        for layout in layouts() {
            assert_eq!(
                objectaudio_ir::layout_name_for(layout.channels),
                Some(layout.name),
                "{}",
                layout.name
            );
        }
    }

    #[test]
    fn internal_for_output_slot_is_a_permutation() {
        for layout in layouts() {
            let mut seen = [false; MAX_CHANNELS];
            let count = layout.channel_count();
            for internal in 0..count {
                let standard = usize::from(layout.internal_for_output_slot[internal]);
                assert!(standard < count, "{}", layout.name);
                assert!(!seen[standard], "{}", layout.name);
                seen[standard] = true;
            }
        }
    }
}
