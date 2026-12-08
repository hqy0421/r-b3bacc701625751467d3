import json
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from framecadence.exchange import decode_project, encode_project, load_project, read_reference
from framecadence.conform.project import Project, Reel, Shot, roll_cut
from framecadence.mapping import Timeline, field_at, reference_position
from framecadence.pixels import HEADER, HEIGHT, WIDTH, raster, render
from framecadence.session import Session

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ConformTests(unittest.TestCase):
    def setUp(self):
        self.project = load_project(EXAMPLES / "station.json")
        self.session = Session(self.project)

    def test_fractional_ticks_and_half_open_cuts(self):
        timeline = self.session.timeline
        self.assertEqual(timeline.cuts, (20, 38, 54))
        self.assertEqual((timeline.sample(19).shot_id, timeline.sample(20).shot_id),
                         ("canopy", "crossing"))
        self.assertEqual(timeline.sample(23).cursor, F(57025, 8000))
        self.assertEqual(timeline.sample(23).seconds, F(23023, 30000))
        self.assertEqual(timeline.sample(37).frame, 21)
        with self.assertRaises(ValueError):
            timeline.sample(68)

    def test_repeated_fields_match_expanded_oracle(self):
        for reel in (self.project.reel("A"), self.project.reel("C")):
            fields = []
            for frame in range(reel.frames):
                for occurrence in range(1, reel.cadence[frame % len(reel.cadence)] + 1):
                    top = (len(fields) % 2 == 0) == (reel.first == "top")
                    fields.append((frame, occurrence, "top" if top else "bottom"))
            self.assertEqual(reel.units, len(fields))
            for unit, expected in enumerate(fields):
                actual = field_at(reel, unit)
                self.assertEqual((actual.frame, actual.occurrence, actual.parity), expected)

    def test_actual_mixed_rows_from_two_film_frames(self):
        sample = self.session.timeline.sample(2)
        self.assertEqual([(field.frame, field.parity) for field in sample.fields],
                         [(1, "top"), (2, "bottom")])
        reel = self.project.reel("A")
        sources = [raster(reel, frame) for frame in (1, 2)]
        rgb = render(self.project, sample)
        stride = 3 * WIDTH
        for row in range(HEIGHT):
            self.assertEqual(rgb[row*stride:(row+1)*stride],
                             sources[row % 2][row*stride:(row+1)*stride])
        self.assertNotEqual(rgb, sources[0])
        self.assertNotEqual(rgb, sources[1])

    def test_isolated_last_field_has_marked_tail_fill(self):
        project = load_project(EXAMPLES / "gate-check.json")
        sample = Timeline(project).sample(0)
        self.assertEqual([(f.frame, f.unit, f.parity, f.synthetic) for f in sample.fields],
                         [(2, 8, "bottom", False), (2, 8, "top", True)])
        self.assertEqual(render(project, sample), raster(project.reel("X"), 2))

    def test_roll_preserves_later_addresses_and_lands_on_reference(self):
        before = self.session.timeline
        self.session.seek(19)
        reference = self.session.source_frame
        self.assertEqual(reference, 15)
        self.session.roll("canopy", 2)
        after = self.session.timeline
        self.assertEqual(after.cuts, (22, 38, 54))
        self.assertEqual(self.session.cursor, 19)
        self.assertEqual(self.session.sample.frame, reference)
        self.assertEqual(self.session.source_frame, reference)
        for frame in range(22, self.project.length):
            old, new = before.sample(frame), after.sample(frame)
            self.assertEqual((new.reel_id, new.cursor, new.frame, new.fields),
                             (old.reel_id, old.cursor, old.frame, old.fields))
        with self.assertRaises(ValueError):
            self.session.roll("canopy", 16)
        self.assertIs(self.session.timeline, after)
        self.assertEqual(self.session.cursor, 19)
        self.session.roll("canopy", -2)
        self.assertEqual(self.session.project, self.project)
        self.assertEqual(self.session.cursor, 19)

    def test_roll_is_rejected_when_reference_leaves_the_same_side(self):
        reel = Reel(id="R", label="Reel", fps=F(24), frames=12, palette="amber", seed=1)
        project = Project(title="Two shots one reel", fps=F(24), reels=(reel,), shots=(
            Shot(id="left", reel_id="R", start=F(0), length=4, speed=F(1)),
            Shot(id="right", reel_id="R", start=F(2), length=4, speed=F(1)),
        ))
        session = Session(project)
        session.seek(2)
        reference = session.source_frame  # film frame 2 pinned at program slot 2
        self.assertEqual(reference, 2)
        session.roll("left", 3)  # cut 4 -> 7; frame 2 still shows on the left at slot 2
        self.assertEqual(session.timeline.cuts, (7,))
        frozen_project, frozen_timeline = session.project, session.timeline
        # The -5 candidate moves the cut to 2: the left shot would keep frames 0-1 only.
        candidate = Timeline(roll_cut(frozen_project, "left", -5))
        self.assertIsNone(reference_position(candidate, "left", "R", 2, reference))
        # The right shot of the same reel genuinely shows frame 2, but the other side
        # of the cut never counts toward keeping the reference.
        self.assertEqual(reference_position(candidate, "right", "R", 2, reference), 4)
        with self.assertRaisesRegex(ValueError, "same side"):
            session.roll("left", -5)
        # The whole roll is discarded: old cut point, cursor and both windows stay.
        self.assertIs(session.project, frozen_project)
        self.assertIs(session.timeline, frozen_timeline)
        self.assertEqual(session.timeline.cuts, (7,))
        self.assertEqual(session.cursor, 2)
        self.assertEqual(session.source_frame, reference)
        self.assertTrue(session.dirty)

    def test_synthetic_tail_fill_does_not_count_as_visible_reference(self):
        project = load_project(EXAMPLES / "gate-check.json")
        timeline = Timeline(project)
        sample = timeline.sample(0)
        self.assertEqual([(f.frame, f.synthetic) for f in sample.fields],
                         [(2, False), (2, True)])
        # Frame 2 has one real field in the slot, so it is genuinely visible.
        self.assertEqual(reference_position(timeline, "near-tail", "X", 0, 2), 0)
        # A frame represented only by the synthetic completion field is not visible.
        self.assertIsNone(reference_position(timeline, "near-tail", "X", 0, 3))

    def test_reference_position_picks_nearest_slot_and_ignores_other_reel(self):
        project = load_project(EXAMPLES / "station.json")
        timeline = Timeline(project)
        # Film frame 13 is genuinely shown at canopy slots 16 and 17.
        self.assertEqual([number for number in range(20)
                          if any(not field.synthetic and field.frame == 13
                                 for field in timeline.sample(number).fields)],
                         [16, 17])
        self.assertEqual(reference_position(timeline, "canopy", "A", 18, 13), 17)
        self.assertEqual(reference_position(timeline, "canopy", "A", 15, 13), 16)
        # Equal distance resolves to the earlier slot.
        self.assertEqual(reference_position(timeline, "canopy", "A", 16.5, 13), 16)
        # Frame numbers collide across reels, but another reel's picture does not count.
        self.assertIsNotNone(reference_position(timeline, "crossing", "B", 25, 4))
        self.assertIsNone(reference_position(timeline, "crossing", "A", 25, 4))

    def test_reel_edit_reinterprets_each_occurrence(self):
        reel = self.project.reel("A")
        old = [self.session.timeline.sample(index) for index in (2, 60)]
        self.session.write_reel(replace(reel, first="bottom"))
        new = [self.session.timeline.sample(index) for index in (2, 60)]
        self.assertEqual([sample.cursor for sample in old], [sample.cursor for sample in new])
        self.assertNotEqual([sample.fields[0].parity for sample in old],
                            [sample.fields[0].parity for sample in new])

    def test_project_and_reference_roundtrip(self):
        self.session.roll("canopy", 2)
        self.session.seek(2)
        with TemporaryDirectory() as tmp:
            saved = Path(tmp) / "project.json"
            package = Path(tmp) / "frame.zip"
            self.session.save(saved)
            self.session.export(package)
            clone = Session(load_project(saved))
            clone.seek(2)
            self.assertEqual(clone.project, self.session.project)
            self.assertEqual(clone.sample, self.session.sample)
            record, image = read_reference(package)
            self.assertEqual(image, HEADER + render(clone.project, clone.sample))
            self.assertEqual(record["source_cursor"], "9/2")
            self.assertEqual([field["frame"] for field in record["fields"]], [1, 2])
            self.assertEqual(record["program_frame"], 2)
            with ZipFile(package, "w") as archive:
                archive.writestr("reference.json", json.dumps(record))
                archive.writestr("reference.ppm", image[:-1] + bytes([image[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "digest"):
                read_reference(package)

    def test_invalid_project_open_leaves_session_intact(self):
        self.session.seek(38)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            data = json.loads(encode_project(self.project))
            data["shots"][0]["start"] = "0/0"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.session.open(path)
        self.assertEqual(self.session.cursor, 38)
        self.assertIs(self.session.project, self.project)
        self.assertEqual(decode_project(encode_project(self.project)), self.project)
