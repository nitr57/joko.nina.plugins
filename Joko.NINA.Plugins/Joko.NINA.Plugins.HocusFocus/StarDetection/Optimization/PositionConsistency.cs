// SPDX-License-Identifier: MPL-2.0

using NINA.Joko.Plugins.HocusFocus.Utility;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Center = (double X, double Y);

namespace NINA.Joko.Plugins.HocusFocus.StarDetection.Optimization {

    /// <summary>
    /// Cross-check detections within ONE sweep, in captured pixels. A star need only recur at one
    /// other focus position. Lack of support is weak evidence, not proof of a false positive.
    /// </summary>
    internal static class PositionConsistency {
        // The wider window seeds registration only. On the test sweeps the field moves by up to
        // eight pixels near the corners. The tight radius is the same as in the catalog check.
        private const double SearchRadius = 16;
        private const double MatchRadius = 2;
        private const int MinimumPairs = 8;
        private const int MaxFitPairs = 96;

        internal static (int Checked, int Repeated) Measure(
            IReadOnlyList<(int FocuserPosition, FrameDetectionResult Detection)> frames,
            IReadOnlyList<bool> recovery, CancellationToken token) {
            var fields = new List<Field>();
            for (int i = 0; i < frames.Count; i++) {
                token.ThrowIfCancellationRequested();
                var (position, detection) = frames[i];
                var centers = detection.StarCenters;
                if (recovery?[i] == true || centers == null || centers.Count < MinimumPairs
                    || centers.Count != detection.StarCount || detection.ImageWidth <= 0 || detection.ImageHeight <= 0) {
                    continue;
                }

                var points = centers.Where(p => p.X >= 0 && p.X < detection.ImageWidth
                    && p.Y >= 0 && p.Y < detection.ImageHeight).ToArray();
                if (points.Length >= MinimumPairs) {
                    fields.Add(new Field(position, points));
                }
            }

            if (fields.Select(f => f.Position).Distinct().Count() < 3) {
                return default;
            }

            // Use the richest exposure as the coordinate system. Never chain transforms across
            // the sweep or compare positions from different fields/runs.
            var anchor = fields.MaxBy(f => f.Points.Length);
            var aligned = new List<Field> { anchor };
            foreach (var field in fields) {
                token.ThrowIfCancellationRequested();
                if (field == anchor) {
                    continue;
                }

                var registered = Register(field, anchor);
                if (registered != null) {
                    aligned.Add(registered);
                }
            }

            if (aligned.Select(f => f.Position).Distinct().Count() < 3) {
                return default;
            }

            // Also compare non-anchor frames. A faint star can disappear in the reference image.
            for (int i = 0; i < aligned.Count; i++) {
                for (int j = 0; j < i; j++) {
                    token.ThrowIfCancellationRequested();
                    var a = aligned[i];
                    var b = aligned[j];
                    if (a.Position == b.Position) {
                        continue;
                    }

                    foreach (var (left, right) in MutualPairs(a, b, MatchRadius)) {
                        a.Repeated[left] = true;
                        b.Repeated[right] = true;
                    }
                }
            }

            return (aligned.Sum(f => f.Points.Length), aligned.Sum(f => f.Repeated.Count(value => value)));
        }

        private static Field Register(Field field, Field anchor) {
            var pairs = MutualPairs(field, anchor, SearchRadius).ToArray();
            if (pairs.Length < MinimumPairs) {
                return null;
            }

            // Use the inspector's deterministic RANSAC similarity model for translation, rotation
            // and focus-dependent scale. Bound the least-squares solve on dense full-frame data.
            var source = new List<Point2D>();
            var target = new List<Point2D>();
            int count = Math.Min(MaxFitPairs, pairs.Length);
            for (int i = 0; i < count; i++) {
                var (left, right) = pairs[(int)((long)i * pairs.Length / count)];
                var a = field.Points[left];
                var b = anchor.Points[right];
                source.Add(new Point2D(a.X, a.Y));
                target.Add(new Point2D(b.X, b.Y));
            }

            SimilarityTransform transform;
            try {
                transform = RANSACRegistration.EstimateSimilarityTransform(
                    source, target, null, null, maxIterations: 24,
                    inlierThreshold: MatchRadius * MatchRadius, minInliers: Math.Max(MinimumPairs, count / 3));
            } catch (InvalidOperationException) {
                // No consensus. Do not count a failed registration as a frame full of noise.
                return null;
            }

            if (!double.IsFinite(transform.Scale) || Math.Abs(transform.Scale - 1) > 0.02
                || !double.IsFinite(transform.Tx) || !double.IsFinite(transform.Ty)) {
                return null;
            }

            var matrix = transform.ToMatrix3x2();
            var projected = field.Points.Select(p => matrix.TransformPoint(p.X, p.Y)).ToArray();
            return new Field(field.Position, projected);
        }

        private static IEnumerable<(int Left, int Right)> MutualPairs(Field a, Field b, double radius) {
            for (int i = 0; i < a.Points.Length; i++) {
                int j = b.Nearest(a.Points[i], radius);
                if (j >= 0 && a.Nearest(b.Points[j], radius) == i) {
                    yield return (i, j);
                }
            }
        }

        // A uniform grid keeps nearest-neighbour searches local. All indices and flags die with
        // this candidate. No image buffers or per-star histories are retained by the objective.
        private sealed class Field {
            private readonly Dictionary<(int X, int Y), int> heads = new();
            private readonly int[] next;

            internal Field(int position, Center[] points) {
                Position = position;
                Points = points;
                Repeated = new bool[points.Length];
                next = new int[points.Length];
                for (int i = 0; i < points.Length; i++) {
                    var cell = (Cell(points[i].X), Cell(points[i].Y));
                    next[i] = heads.GetValueOrDefault(cell, -1);
                    heads[cell] = i;
                }
            }

            internal int Position { get; }

            internal Center[] Points { get; }

            internal bool[] Repeated { get; }

            private static int Cell(double v) => (int)Math.Floor(v / SearchRadius);

            internal int Nearest(Center p, double radius) {
                int best = -1;
                double minDistance = radius * radius;
                for (int y = Cell(p.Y - radius); y <= Cell(p.Y + radius); y++) {
                    for (int x = Cell(p.X - radius); x <= Cell(p.X + radius); x++) {
                        for (int i = heads.GetValueOrDefault((x, y), -1); i >= 0; i = next[i]) {
                            var dx = Points[i].X - p.X;
                            var dy = Points[i].Y - p.Y;
                            double distance = dx * dx + dy * dy;
                            if (distance <= minDistance) {
                                minDistance = distance;
                                best = i;
                            }
                        }
                    }
                }

                return best;
            }
        }
    }
}
