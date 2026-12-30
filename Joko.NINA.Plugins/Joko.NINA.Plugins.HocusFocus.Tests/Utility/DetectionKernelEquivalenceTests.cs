#region "copyright"

/*
    Copyright © 2021 - 2026 George Hilios <ghilios+NINA@googlemail.com>

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#endregion "copyright"

using NINA.Core.Enum;
using NINA.Joko.Plugins.HocusFocus.Utility;
using NUnit.Framework;
using OpenCvSharp;
using Size = OpenCvSharp.Size;

namespace NINA.Joko.Plugins.HocusFocus.Tests.Utility {

    /// <summary>
    /// The star detector's image functions must return the bits of <see cref="ReferenceDetectionKernels"/>, so that their
    /// optimization cannot change a detected star. The sizes cover images smaller than a filter or a SIMD vector, odd
    /// widths, and heights around the boundaries of the bands that the filters process in parallel.
    /// </summary>
    [TestFixture]
    public class DetectionKernelEquivalenceTests {

        private static readonly Size[] Sizes = {
            new(1, 1), new(2, 1), new(1, 2), new(40, 1), new(1, 40), new(3, 3), new(5, 4), new(4, 5), new(10, 10), new(11, 31),
            new(12, 32), new(13, 33), new(64, 48), new(67, 127), new(9, 255), new(17, 256), new(130, 257), new(321, 391), new(50, 530)
        };

        private static readonly SensorType[] BayerPatterns = {
            SensorType.RGGB, SensorType.RGBG, SensorType.GRGB, SensorType.GRBG,
            SensorType.GBGR, SensorType.GBRG, SensorType.BGRG, SensorType.BGGR
        };

        public enum Content {
            Camera,          // background noise, stars and hot pixels in whole counts
            Filtered,        // the same with fractions of counts, as after a blur
            StructureMap,    // mostly exact zeros
            Constant,
            AnyFloat         // negative values, zeros of both signs, denormals, infinities and NaN
        }

        private static ushort[] CreateCounts(Size size) {
            var random = new Random(1);
            var counts = new ushort[size.Width * size.Height];
            for (int i = 0; i < counts.Length; ++i) {
                counts[i] = random.Next(40) switch {
                    0 => (ushort)random.Next(65536),
                    1 => 65535,
                    2 => 0,
                    _ => (ushort)(600 + random.Next(80))
                };
            }
            return counts;
        }

        private static unsafe Mat CreateImage(Size size, Content content) {
            var random = new Random(2);
            var counts = CreateCounts(size);
            var image = new Mat(size, MatType.CV_32F);
            var pixels = (float*)image.DataPointer;
            for (int i = 0; i < counts.Length; ++i) {
                pixels[i] = content switch {
                    Content.Camera => counts[i] / 65536f,
                    Content.Filtered => (counts[i] + random.NextSingle()) / 65537f,
                    Content.StructureMap => Math.Max(0f, random.NextSingle() - 0.6f) / 100f,
                    Content.Constant => 0.0123f,
                    _ => random.Next(9) switch {
                        0 => float.NaN,
                        1 => float.NegativeInfinity,
                        2 => float.PositiveInfinity,
                        3 => -0f,
                        4 => 0f,
                        5 => float.Epsilon,
                        6 => -random.NextSingle(),
                        7 => 1e6f * random.NextSingle(),
                        _ => random.NextSingle()
                    }
                };
            }
            return image;
        }

        private static Mat CreateParent(Size viewSize, Content content) => CreateImage(new Size(viewSize.Width + 7, viewSize.Height + 9), content);

        /// <summary>A view into a larger image: its rows are not adjacent in memory, and OpenCV may read around it.</summary>
        private static Mat ViewInto(Mat parent, Size size) => parent.SubMat(new Rect(3, 4, size.Width, size.Height));

        private static unsafe void AssertSameBits(Mat actual, Mat expected, string message = null) {
            Assert.That((actual.Type(), actual.Size()), Is.EqualTo((expected.Type(), expected.Size())));
            int pixelBytes = expected.ElemSize();
            int rowBytes = expected.Cols * pixelBytes;
            for (int y = 0; y < expected.Rows; ++y) {
                int sameBytes = new ReadOnlySpan<byte>((void*)actual.Ptr(y), rowBytes).CommonPrefixLength(new ReadOnlySpan<byte>((void*)expected.Ptr(y), rowBytes));
                if (sameBytes < rowBytes) {
                    Assert.Fail($"{message} first different pixel at x {sameBytes / pixelBytes}, y {y} of {expected.Size()}");
                }
            }
        }

        private static void AssertSameValues<T>(T[] actual, T[] expected, string message) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            int same = actual.AsSpan().CommonPrefixLength(expected);
            if (same < expected.Length) {
                Assert.Fail($"{message}: first difference at index {same}, {actual[same]} instead of {expected[same]}");
            }
        }

        [Test]
        public void ToOpenCVMat_EveryValueAndBitDepth_MatchesReference([Values(8, 10, 12, 14, 16)] int bitDepth) {
            var values = Enumerable.Range(0, 65536).Select(v => (ushort)v).ToArray();
            using var actual = CvImageUtility.ToOpenCVMat(values, bitDepth, 256, 256);
            using var expected = ReferenceDetectionKernels.ToOpenCVMat(values, bitDepth, 256, 256);
            AssertSameBits(actual, expected);
        }

        [Test]
        public void ToOpenCVMat_EverySize_MatchesReference([ValueSource(nameof(Sizes))] Size size) {
            var counts = CreateCounts(size);
            using var actual = CvImageUtility.ToOpenCVMat(counts, 16, size.Width, size.Height);
            using var expected = ReferenceDetectionKernels.ToOpenCVMat(counts, 16, size.Width, size.Height);
            AssertSameBits(actual, expected);
        }

        [Test]
        public void HoldPixels_KeepsThePixelsOfADisposedImage() {
            var image = CreateImage(new Size(13, 17), Content.Camera);
            using var expected = image.Clone();
            using var held = DetectionKernels.HoldPixels(image);
            image.Dispose();
            // If nothing held the pixels, Dispose would free them, and the next image of this size would take their memory
            using var other = new Mat(expected.Size(), expected.Type(), Scalar.All(1));
            AssertSameBits(held, expected);
        }

        [Test]
        public void Copy_MatchesCopyTo([ValueSource(nameof(Sizes))] Size size, [Values(MatType.CV_32F, MatType.CV_16U)] int type, [Values] bool fromAView) {
            using var floats = CreateParent(size, Content.Camera);
            using var parent = new Mat();
            floats.ConvertTo(parent, type, type == MatType.CV_32F ? 1 : 65536);
            using var view = ViewInto(parent, size);
            using var continuous = view.Clone();
            var source = fromAView ? view : continuous;

            // Into an empty image, into one of another size and type, and into a view, whose surroundings must not change
            using var created = new Mat();
            using var replaced = new Mat(3, 5, MatType.CV_8UC3);
            using var actualParent = new Mat(parent.Size(), type, new Scalar(7));
            using var expectedParent = actualParent.Clone();
            using var actualView = ViewInto(actualParent, size);
            using var expectedView = ViewInto(expectedParent, size);
            DetectionKernels.Copy(source, created);
            DetectionKernels.Copy(source, replaced);
            DetectionKernels.Copy(source, actualView);
            source.CopyTo(expectedView);
            AssertSameBits(created, continuous, "into an empty image:");
            AssertSameBits(replaced, continuous, "into another size and type:");
            AssertSameBits(actualParent, expectedParent, "into a view:");
        }

        // With kernel size 131, a band needs more rows than the minimum of 128
        [Test]
        public void ConvolveGaussian_InPlace_MatchesReference(
            [ValueSource(nameof(Sizes))] Size size,
            [Values(3, 5, 9, 17, 41, 131)] int kernelSize,
            [Values(Content.Filtered, Content.AnyFloat)] Content content) {
            using var actual = CreateImage(size, content);
            using var expected = actual.Clone();
            CvImageUtility.ConvolveGaussian(actual, actual, kernelSize);
            ReferenceDetectionKernels.ConvolveGaussian(expected, expected, kernelSize);
            AssertSameBits(actual, expected);
        }

        [Test]
        public void ConvolveGaussian_InPlaceInAView_MatchesReference() {
            var size = new Size(120, 300);
            using var actualParent = CreateParent(size, Content.Filtered);
            using var expectedParent = actualParent.Clone();
            using var actual = ViewInto(actualParent, size);
            using var expected = ViewInto(expectedParent, size);
            CvImageUtility.ConvolveGaussian(actual, actual, kernelSize: 9);
            ReferenceDetectionKernels.ConvolveGaussian(expected, expected, kernelSize: 9);
            AssertSameBits(actualParent, expectedParent);
        }

        [Test]
        public void ConvolveGaussian_IntoAnotherImage_MatchesReference() {
            using var source = CreateImage(new Size(321, 391), Content.Filtered);
            using var original = source.Clone();
            using var actual = new Mat();
            using var expected = new Mat();
            CvImageUtility.ConvolveGaussian(source, actual, kernelSize: 7, sigma: 2.5);
            ReferenceDetectionKernels.ConvolveGaussian(source, expected, kernelSize: 7, sigma: 2.5);
            AssertSameBits(actual, expected);
            AssertSameBits(source, original, "source:");
        }

        [Test]
        public void HotpixelFilterWithThresholding_MatchesReference(
            [ValueSource(nameof(Sizes))] Size size,
            [Values(Content.Camera, Content.Filtered, Content.StructureMap, Content.AnyFloat)] Content content,
            [Values(0.0, 0.001, 0.3)] double threshold) {
            using var actual = CreateImage(size, content);
            using var expected = actual.Clone();
            var actualCount = HotpixelFiltering.HotpixelFilterWithThresholding(actual, threshold);
            var expectedCount = ReferenceDetectionKernels.HotpixelFilterWithThresholding(expected, threshold);
            AssertSameBits(actual, expected);
            Assert.That(actualCount, Is.EqualTo(expectedCount));
        }

        [Test]
        public void HotpixelFilterWithThresholding_OtherTypesAndViews_MatchesReference([Values(MatType.CV_32F, MatType.CV_16U, MatType.CV_8U)] int type, [Values] bool inAView) {
            var (scale, threshold) = type switch {
                MatType.CV_32F => (1.0, 0.001),
                MatType.CV_16U => (65536.0, 65.5),
                _ => (2560.0, 3.0)
            };
            var size = new Size(121, 100);
            using var floats = CreateParent(size, Content.Camera);
            using var actualParent = new Mat();
            floats.ConvertTo(actualParent, type, scale);
            using var expectedParent = actualParent.Clone();
            using var actualView = ViewInto(actualParent, size);
            using var expectedView = ViewInto(expectedParent, size);
            var actualCount = HotpixelFiltering.HotpixelFilterWithThresholding(inAView ? actualView : actualParent, threshold);
            var expectedCount = ReferenceDetectionKernels.HotpixelFilterWithThresholding(inAView ? expectedView : expectedParent, threshold);
            AssertSameBits(actualParent, expectedParent);
            Assert.That(actualCount, Is.EqualTo(expectedCount).And.Positive);
        }

        [Test]
        public void CFAHotpixelFilter_MatchesReference([ValueSource(nameof(Sizes))] Size size, [ValueSource(nameof(BayerPatterns))] SensorType pattern) {
            foreach (ushort threshold in new ushort[] { 0, 1, 65, 40000, 65535 }) {
                var actual = CreateCounts(size);
                var expected = CreateCounts(size);
                var actualCount = Run(() => HotpixelFiltering.CFAHotpixelFilter(new RawImageData(actual, size.Width, size.Height), pattern, threshold));
                var expectedCount = Run(() => ReferenceDetectionKernels.CFAHotpixelFilter(new RawImageData(expected, size.Width, size.Height), pattern, threshold));
                AssertSameValues(actual, expected, $"pixels, threshold {threshold}");
                Assert.That(actualCount, Is.EqualTo(expectedCount), $"threshold {threshold}");
            }

            // Both versions need at least four pixels in each direction. For smaller images they must stop at the same pixel.
            static long? Run(Func<long> filter) {
                try {
                    return filter();
                } catch (IndexOutOfRangeException) {
                    return null;
                }
            }
        }

        [Test]
        public void KappaSigmaNoiseEstimate_MatchesReference([ValueSource(nameof(Sizes))] Size size, [Values] Content content) {
            using var image = CreateImage(size, content);
            AssertSameNoise(image);
        }

        [Test]
        public void KappaSigmaNoiseEstimate_InAView_MatchesReference() {
            var size = new Size(121, 100);
            using var parent = CreateParent(size, Content.Filtered);
            using var view = ViewInto(parent, size);
            AssertSameNoise(view);
        }

        [Test]
        public void KappaSigmaNoiseEstimate_LimitOnAPixelValue_MatchesReference() {
            // 90 pixels of 600 counts and 10 of 700 have a mean of 610 and a sigma of 30. With a clipping multiplier of 3,
            // the upper limit is exactly 700, and those pixels still count.
            using var image = new Mat(10, 10, MatType.CV_32F, new Scalar(600 / 65536.0));
            using var brighterRow = image.Row(0);
            brighterRow.SetTo(new Scalar(700 / 65536.0));
            AssertSameNoise(image);
        }

        private static void AssertSameNoise(Mat image) {
            foreach (var (clippingMultiplier, allowedError, maxIterations) in new[] { (4.0, 0.00001, 5), (3.0, 0.00001, 5), (1.5, 0.0, 5), (3.0, 0.0, 1) }) {
                var actual = CvImageUtility.KappaSigmaNoiseEstimate(image, clippingMultiplier, allowedError, maxIterations);
                var expected = ReferenceDetectionKernels.KappaSigmaNoiseEstimate(image, clippingMultiplier, allowedError, maxIterations);
                Assert.That((actual.Sigma, actual.BackgroundMean, actual.NumIterations), Is.EqualTo((expected.Sigma, expected.BackgroundMean, expected.NumIterations)),
                    $"clipping multiplier {clippingMultiplier}, {maxIterations} iterations");
            }
        }

        [Test]
        public void CalculateStatistics_Histogram_MatchesReference([ValueSource(nameof(Sizes))] Size size, [Values] Content content, [Values] bool useLogHistogram) {
            using var image = CreateImage(size, content);
            var inner = new Rect(size.Width / 3, size.Height / 3, size.Width - size.Width / 3, size.Height - size.Height / 3);
            foreach (var rect in new Rect?[] { null, inner }) {
                foreach (var range in new CvImageUtility.Ranged?[] { null, new CvImageUtility.Ranged(0.0, 1.1) }) {
                    var expected = Run(() => ReferenceDetectionKernels.CalculateStatistics_Histogram(image, useLogHistogram, range, rect));
                    Assert.That(Run(() => CvImageUtility.CalculateStatistics_Histogram(image, useLogHistogram, range, rect)), Is.EqualTo(expected), $"rect {rect}, range {range.HasValue}");
                }
            }

            // The text shows every bit of the values. Without a pixel in the range, both versions throw.
            static string Run(Func<CvImageStatistics> calculate) {
                try {
                    return calculate().ToString();
                } catch (IndexOutOfRangeException e) {
                    return e.GetType().Name;
                }
            }
        }

        [Test]
        public void ComputeLocalBackgroundGrid_MatchesReference([ValueSource(nameof(Sizes))] Size size, [Values] Content content, [Values(1, 2, 7, 16, 128)] int blockSize) {
            using var image = CreateImage(size, content);
            AssertSameGrid(image, blockSize);
        }

        [Test]
        public void ComputeLocalBackgroundGrid_InAView_MatchesReference() {
            var size = new Size(121, 100);
            using var parent = CreateParent(size, Content.Filtered);
            using var view = ViewInto(parent, size);
            AssertSameGrid(view, blockSize: 32);
        }

        [Test]
        [NonParallelizable]
        public async Task NoiseGrid_CompletesWhileAnalysisWorkersAreBusy() {
            var scheduler = ParallelExecution.SharedScheduler;
            using var busy = new CountdownEvent(scheduler.MaximumConcurrencyLevel);
            using var release = new ManualResetEventSlim();
            using var image = new Mat(256, 256, MatType.CV_32FC1, Scalar.All(0.1));
            var workers = Enumerable.Range(0, busy.InitialCount).Select(_ => Task.Factory.StartNew(() => {
                busy.Signal();
                release.Wait(TimeSpan.FromSeconds(15));
            }, CancellationToken.None, TaskCreationOptions.DenyChildAttach, scheduler)).ToArray();

            Task grid = Task.CompletedTask;
            try {
                Assert.That(busy.Wait(TimeSpan.FromSeconds(10)), Is.True);
                grid = Task.Factory.StartNew(() => CvImageUtility.ComputeNoiseGrid(image, 128, 0),
                    CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                await grid.WaitAsync(TimeSpan.FromSeconds(2));
            } finally {
                release.Set();
                await Task.WhenAll(workers.Append(grid));
            }
        }

        private static void AssertSameGrid(Mat image, int blockSize) {
            foreach (float sigmaFloor in new[] { 0f, 1e-3f }) {
                var actual = CvImageUtility.ComputeLocalBackgroundGrid(image, blockSize, sigmaFloor);
                var expected = ReferenceDetectionKernels.ComputeLocalBackgroundGrid(image, blockSize, sigmaFloor);
                Assert.That((actual.GridRows, actual.GridCols, actual.BlockSize), Is.EqualTo((expected.GridRows, expected.GridCols, expected.BlockSize)));
                // Compared as floats, not as bits: a median of zero may have the other sign
                AssertSameValues(actual.Median, expected.Median, "median");
                AssertSameValues(actual.Sigma, expected.Sigma, "sigma");

                var noise = CvImageUtility.ComputeNoiseGrid(image, blockSize, sigmaFloor);
                AssertSameValues(noise.Median, expected.Median, "noise grid median");
                AssertSameValues(noise.Sigma, expected.Sigma, "noise grid sigma");
            }
        }
    }
}
