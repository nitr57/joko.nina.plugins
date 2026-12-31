// SPDX-License-Identifier: MPL-2.0

using NINA.Joko.Plugins.HocusFocus.StarDetection.Optimization;
using NUnit.Framework;
using System;
using System.Linq;
using System.Threading;
using Center = (double X, double Y);

namespace NINA.Joko.Plugins.HocusFocus.Tests.StarDetection.Optimization;

[TestFixture]
public class PositionConsistencyTests {
    private static (int FocuserPosition, FrameDetectionResult Detection) Frame(
        int position, double shift = 0, params Center[] extra) {
        var grid = from i in Enumerable.Range(0, 4)
                   from j in Enumerable.Range(0, 4)
                   select (120.0 + 150 * i, 120.0 + 140 * j);
        var points = grid.Concat(extra).Select(point => {
            var (x, y) = point;
            // Small scale change and rotation in addition to the translation.
            return (x + shift * (1 + x * 0.0005 - y * 0.001), y + shift * (x * 0.001 + y * 0.0005));
        }).ToArray();

        return (position, new FrameDetectionResult {
            ImageWidth = 1000,
            ImageHeight = 1000,
            StarCount = points.Length,
            StarCenters = points
        });
    }

    [Test]
    public void RegistersFieldMotionWithoutConfirmingMovingSource() {
        var frames = new[] { Frame(1, 0, (760, 700)), Frame(2, 8, (810, 700)), Frame(3, -6, (860, 700)) };

        Assert.That(PositionConsistency.Measure(frames, null, default), Is.EqualTo((51, 48)));
    }

    [Test]
    public void SameFocusAndRecoveryFramesCannotConfirmAnIsolatedSource() {
        var frames = new[] {
            Frame(1, 0, (800, 700)), Frame(1, 0, (800, 700)), Frame(2), Frame(3), Frame(4, 0, (800, 700))
        };
        var recovery = new[] { false, false, false, false, true };

        Assert.That(PositionConsistency.Measure(frames, recovery, default), Is.EqualTo((66, 64)));
    }

    [Test]
    public void SupportsStarsMissingFromAnchorButDoesNotDoubleCountCloseNeighbours() {
        var frames = new[] {
            Frame(1, 0, (800, 800), (890, 760)), Frame(2, 0, (700, 700), (701, 700)), Frame(3, 0, (700, 700))
        };

        Assert.That(PositionConsistency.Measure(frames, null, default), Is.EqualTo((53, 50)));
    }

    [Test]
    public void RequiresThreeRegisteredPositionsAndSkipsMissingData() {
        var invalid = Frame(4);
        invalid.Detection.StarCenters = null;
        var frames = new[] { Frame(1), Frame(1), Frame(2), Frame(3, 50), invalid };

        Assert.That(PositionConsistency.Measure(frames, null, default), Is.EqualTo((0, 0)));
        Assert.That(PositionConsistency.Measure(frames.Append(Frame(5)).ToArray(), null, default), Is.EqualTo((64, 64)));
    }

    [TestCase(1.99, 50)]
    [TestCase(2.01, 48)]
    public void MatchRadiusIsTwoCapturedPixels(double separation, int repeated) {
        var frames = new[] {
            Frame(1, 0, (850, 600), (890, 760)), Frame(2, 0, (799, 700)), Frame(3, 0, (799 + separation, 700))
        };

        Assert.That(PositionConsistency.Measure(frames, null, default), Is.EqualTo((52, repeated)));
    }

    [Test]
    public void IgnoresInvalidCoordinatesAndIncompleteStarLists() {
        var trimmed = Frame(4);
        trimmed.Detection.StarCount++;
        var frames = new[] {
            Frame(1, 0, (double.NaN, 30)), Frame(2, 0, (-1, 25)), Frame(3, 0, (1000, 10)), trimmed
        };

        Assert.That(PositionConsistency.Measure(frames, null, default), Is.EqualTo((48, 48)));
    }

    [Test]
    public void HonorsCancellation() {
        Assert.Throws<OperationCanceledException>(() =>
            PositionConsistency.Measure(new[] { Frame(1) }, null, new CancellationToken(true)));
    }

    [Test]
    public void ObjectivePenalizesUnsupportedFractionOnlyWhenMeasuredAndEnabled() {
        var metrics = new RunEvaluationMetrics {
            FrameStarCounts = new[] { 20, 20, 20 },
            StepSize = 100,
            SigmaFocus = 1,
            RSquared = 0.99
        };
        var constants = new ObjectiveConstants { Wtie = 0 };
        var baseline = OptimizationObjective.JRun(metrics, constants);
        Assert.That(baseline, Is.Positive);

        metrics.PositionsChecked = 60;
        metrics.PositionsRepeated = 60;
        Assert.That(OptimizationObjective.JRun(metrics, constants), Is.EqualTo(baseline));

        metrics.PositionsRepeated = 30;
        Assert.That(OptimizationObjective.JRun(metrics, constants), Is.EqualTo(baseline * 0.995).Within(1e-12));

        constants.PositionMismatchStrength = 0;
        Assert.That(OptimizationObjective.JRun(metrics, constants), Is.EqualTo(baseline));
    }
}
