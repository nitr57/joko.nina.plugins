#region "copyright"

/*
    Copyright © 2021 - 2026 George Hilios <ghilios+NINA@googlemail.com>

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#endregion "copyright"

using OpenCvSharp;
using System;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading;
using System.Threading.Tasks;

namespace NINA.Joko.Plugins.HocusFocus.Utility {

    /// <summary>
    /// Helpers for the star detector and for the fast versions of its functions in <see cref="CvImageUtility"/> and
    /// <see cref="HotpixelFiltering"/>. They return the bits of the whole-image OpenCV calls, loops and sorts they replaced;
    /// only a median of zero or NaN can be encoded differently. DetectionKernelEquivalenceTests checks this against copies
    /// of the former code.
    /// </summary>
    internal static class DetectionKernels {

        // Without a cancellation token: StarDetector.BuildDetectionContextInternal must not unwind while its noise estimate
        // tasks are running
        internal static ParallelOptions Options => ParallelExecution.CreateOptions(0, CancellationToken.None);

        /// <summary>
        /// Returns a second header for the pixels of <paramref name="image"/>, which keeps them allocated until it is
        /// disposed. A detection that fails disposes its images without waiting for its noise estimate tasks, and reading
        /// freed pixels would end the process.
        /// </summary>
        internal static Mat HoldPixels(Mat image) => new Mat(image, OpenCvSharp.Range.All);

        /// <summary>
        /// Does the same as <c>source.CopyTo(destination)</c>, with the rows in parallel.
        /// </summary>
        internal static unsafe void Copy(Mat source, Mat destination) {
            destination.Create(source.Size(), source.Type());
            long rowBytes = (long)source.Cols * source.ElemSize();
            long sourceStep = source.Step();
            long destinationStep = destination.Step();
            var sourceData = source.DataPointer;
            var destinationData = destination.DataPointer;
            Parallel.For(0, source.Rows, Options, y =>
                Buffer.MemoryCopy(sourceData + y * sourceStep, destinationData + y * destinationStep, rowBytes, rowBytes));
        }

        /// <summary>
        /// Filters <paramref name="image"/> in place, in horizontal bands that run in parallel, with the result of one call
        /// for the whole image. Only the rows around the band boundaries are copied.
        /// </summary>
        /// <param name="halo">The number of rows above and below a pixel that its filtered value depends on.</param>
        /// <param name="minBandRows">The minimum height of a band.</param>
        /// <param name="filter">
        /// Called as filter(window, firstRow, endRow) from several threads at once. Replaces the rows [firstRow, endRow) of
        /// the window, which also contains the halo rows next to them unless the image ends there.
        /// </param>
        internal static void FilterBandsInPlace(Mat image, int halo, int minBandRows, Action<Mat, int, int> filter) {
            // A view is filtered in one piece: SepFilter2D also reads the pixels of the parent around it, which a copy lacks.
            // With at least 4 * halo rows per band, the copied rows of neighboring boundaries do not overlap.
            bool isView = image.IsSubmatrix();
            int height = image.Rows;
            int numBands = isView ? 1 : Math.Max(1, height / Math.Max(minBandRows, 4 * halo));
            int FirstRow(int band) => (int)((long)height * band / numBands);

            // The halo rows on both sides of a boundary depend on both bands. They are filtered in copies before any band
            // changes the image, and written back after the last one.
            var seams = new Mat[numBands];
            try {
                Parallel.For(1, numBands, Options, band => {
                    using var original = image.RowRange(FirstRow(band) - 2 * halo, FirstRow(band) + 2 * halo);
                    seams[band] = original.Clone();
                    filter(seams[band], halo, 3 * halo);
                });
                Parallel.For(0, numBands, Options, band => {
                    int firstRow = band == 0 ? 0 : FirstRow(band) + halo;
                    int endRow = band == numBands - 1 ? height : FirstRow(band + 1) - halo;
                    int windowStart = Math.Max(0, firstRow - halo);
                    using var window = image.RowRange(windowStart, Math.Min(height, endRow + halo));
                    filter(window, firstRow - windowStart, endRow - windowStart);
                });
                for (int band = 1; band < numBands; ++band) {
                    using var filtered = seams[band].RowRange(halo, 3 * halo);
                    using var target = image.RowRange(FirstRow(band) - halo, FirstRow(band) + halo);
                    filtered.CopyTo(target);
                }
            } finally {
                foreach (var seam in seams) {
                    seam?.Dispose();
                }
            }
        }

        /// <summary>
        /// Adds the pixels to a histogram with <paramref name="numBuckets"/> equal buckets over [0, 1). Values outside this
        /// range count in the first or last bucket.
        /// </summary>
        internal static unsafe void AddToHistogram(float* data, long stride, int width, int height, uint[] histogram, int numBuckets) {
            Parallel.For(0, height, Options, () => {
                var counts = ArrayPool<uint>.Shared.Rent(numBuckets);
                Array.Clear(counts, 0, numBuckets);
                return counts;
            }, (y, _, counts) => {
                var row = data + y * stride;
                for (int x = 0; x < width; ++x) {
                    // Exact in float, because numBuckets is a power of two
                    ++counts[Math.Clamp((int)(row[x] * numBuckets), 0, numBuckets - 1)];
                }
                return counts;
            }, counts => {
                lock (histogram) {
                    for (int i = 0; i < numBuckets; ++i) {
                        histogram[i] += counts[i];
                    }
                }
                ArrayPool<uint>.Shared.Return(counts);
            });
        }

        /// <summary>
        /// Mean and standard deviation of the values in [low, high], as <c>Cv2.InRange</c> and <c>Cv2.MeanStdDev</c> with its
        /// mask return them. Every addition rounds, so this loop cannot run in parallel: the pixels must be added in
        /// OpenCV's order.
        /// </summary>
        internal static unsafe (double Mean, double StdDev) MeanStdDevInRange(Mat image, float low, float high) {
            int width = image.Cols;
            int height = image.Rows;
            long stride = image.Step() / sizeof(float);
            var data = (float*)image.DataPointer;
            long count = 0;
            double sum = 0.0d;
            double sumOfSquares = 0.0d;
            for (int y = 0; y < height; ++y) {
                var row = data + y * stride;
                for (int x = 0; x < width; ++x) {
                    // Read as float first: a conversion to double straight from memory (cvtss2sd) makes x64 CPUs wait for
                    // the previous pixel, and the loop takes three times as long
                    float pixel = row[x];
                    if (pixel >= low && pixel <= high) {
                        double value = pixel;
                        sum += value;
                        sumOfSquares += value * value;
                        ++count;
                    }
                }
            }

            double scale = count > 0 ? 1.0d / count : 0.0d;
            double mean = sum * scale;
            // GCC compiles this step of OpenCV to a fused multiply-add on ARM64, so sumOfSquares * scale is not rounded there.
            // On x64 it is, because not every CPU has FMA.
            double variance = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
                ? Math.FusedMultiplyAdd(sumOfSquares, scale, -(mean * mean))
                : sumOfSquares * scale - mean * mean;
            return (mean, Math.Sqrt(Math.Max(variance, 0.0d)));
        }

        /// <summary>
        /// The value that <c>Array.Sort</c> would put at <paramref name="index"/>: the largest float that has at most
        /// <paramref name="index"/> values below it. A zero is returned as +0. A binary search over all floats finds it in at
        /// most 32 counting passes, about twice as fast as a quickselect (measured on x64). Unlike
        /// <c>MathUtility.NthOrderStatisticFloat</c>, it stays fast when many values are equal, as in a structure map.
        /// </summary>
        internal static float OrderStatistic(float[] values, int count, int index) {
            uint low = 0x007FFFFE;   // NaN, which Array.Sort puts before -infinity
            uint high = 0xFF800000;  // +infinity
            while (low < high) {
                uint middle = high - (high - low) / 2;
                if (CountBelow(values, count, FloatOfRank(middle)) <= index) {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }
            return FloatOfRank(low);
        }

        // Numbers the floats in ascending order: 0x007FFFFF is -infinity, 0x7FFFFFFF is -0, 0x80000000 is +0
        private static float FloatOfRank(uint rank) => BitConverter.UInt32BitsToSingle(rank >= 0x80000000 ? rank - 0x80000000 : ~rank);

        // NaN counts as below every limit
        private static unsafe int CountBelow(float[] values, int count, float limit) {
            var limits = Vector128.Create(limit);
            var notBelow1 = Vector128<int>.Zero;
            var notBelow2 = Vector128<int>.Zero;
            int i = 0;
            fixed (float* p = values) {
                // A true comparison sets all bits of its lane, which is -1
                for (; i <= count - 8; i += 8) {
                    notBelow1 -= Vector128.GreaterThanOrEqual(Vector128.Load(p + i), limits).AsInt32();
                    notBelow2 -= Vector128.GreaterThanOrEqual(Vector128.Load(p + i + 4), limits).AsInt32();
                }
            }
            int below = i - Vector128.Sum(notBelow1 + notBelow2);
            for (; i < count; ++i) {
                if (!(values[i] >= limit)) {
                    ++below;
                }
            }
            return below;
        }
    }
}
