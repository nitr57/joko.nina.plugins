#region "copyright"

/*
    Copyright © 2021 - 2026 George Hilios <ghilios+NINA@googlemail.com>

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#endregion "copyright"

using Accord.Imaging;
using NINA.Core.Enum;
using NINA.Core.Locale;
using OpenCvSharp;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace NINA.Joko.Plugins.HocusFocus.Utility {

    public class RawImageData {

        public RawImageData(ushort[] imageData, int width, int height) {
            if (imageData.Length != (width * height)) {
                throw new ArgumentException($"Image Data array length {imageData.Length} does not equal expected length for {width} x {height}");
            }

            this.Data = imageData;
            this.Width = width;
            this.Height = height;
        }

        public ushort[] Data { get; private set; }

        public int Width { get; private set; }

        public int Height { get; private set; }

        public ushort GetPixel(int x, int y) {
            return Data[y * Width + x];
        }

        public void SetPixel(int x, int y, ushort value) {
            Data[y * Width + x] = value;
        }
    }

    public static class HotpixelFiltering {

        public static void HotpixelFilter(Mat m) {
            Cv2.MedianBlur(m, m, 3);
        }

        public static long HotpixelFilterWithThresholding(Mat m, double threshold) {
            long numHotpixels = 0;
            // Bands of few rows keep the temporary images in the CPU cache
            DetectionKernels.FilterBandsInPlace(m, halo: 1, minBandRows: 16, (window, firstRow, endRow) => {
                // MedianBlur does not read past a view, so it gets the whole window
                using var blurredWindow = new Mat();
                Cv2.MedianBlur(window, blurredWindow, 3);
                using var blurred = blurredWindow.RowRange(firstRow, endRow);
                using var rows = window.RowRange(firstRow, endRow);
                using var diff = new Mat();
                Cv2.Absdiff(rows, blurred, diff);
                using var mask = new Mat();
                Cv2.Compare(diff, threshold, mask, CmpType.GT);
                Interlocked.Add(ref numHotpixels, Cv2.CountNonZero(mask));
                Cv2.CopyTo(blurred, rows, mask);
            });
            return numHotpixels;
        }

        public static long CFAHotpixelFilter(RawImageData imageData, SensorType bayerPattern, ushort threshold) {
            long numHotpixels = 0;
            int firstRowG, secondRowG;
            if (bayerPattern == SensorType.BGGR) {
                firstRowG = 1;
                secondRowG = 0;
            } else if (bayerPattern == SensorType.BGRG) {
                firstRowG = 1;
                secondRowG = 1;
            } else if (bayerPattern == SensorType.GBGR) {
                firstRowG = 0;
                secondRowG = 0;
            } else if (bayerPattern == SensorType.GBRG) {
                firstRowG = 0;
                secondRowG = 1;
            } else if (bayerPattern == SensorType.GRBG) {
                firstRowG = 0;
                secondRowG = 1;
            } else if (bayerPattern == SensorType.GRGB) {
                firstRowG = 0;
                secondRowG = 0;
            } else if (bayerPattern == SensorType.RGBG) {
                firstRowG = 1;
                secondRowG = 1;
            } else if (bayerPattern == SensorType.RGGB) {
                firstRowG = 1;
                secondRowG = 0;
            } else {
                throw new InvalidImagePropertiesException(string.Format(Loc.Instance["LblUnsupportedCfaPattern"], bayerPattern));
            }

            int intThreshold = threshold;
            for (int y = 0; y < imageData.Height; ++y) {
                bool useAdjacent;
                if (y % 2 == 0) {
                    useAdjacent = firstRowG == 0;
                } else {
                    useAdjacent = secondRowG == 0;
                }

                for (int x = 0; x < imageData.Width; ++x) {
                    if (x == 2 && y >= 2 && y < imageData.Height - 2) {
                        // Skips an even number of pixels, so useAdjacent stays valid
                        x += FilterInteriorPixels(imageData, x: x, y: y, useAdjacent: useAdjacent, threshold: threshold, ref numHotpixels);
                    }
                    if (ApplyHotpixelFilter(imageData, x: x, y: y, useAdjacent: useAdjacent, threshold: intThreshold)) {
                        ++numHotpixels;
                    }
                    useAdjacent = !useAdjacent;
                }
            }
            return numHotpixels;
        }

        /// <summary>
        /// Does the same as <see cref="ApplyHotpixelFilter"/> for the pixels of row <paramref name="y"/> from
        /// <paramref name="x"/> on, eight at a time, and stops at least two pixels before the right edge. The caller must keep
        /// x and y at least two pixels away from the other edges, which are not checked. Eight at a time works in place,
        /// because a pixel does not depend on the others in its row. The rows cannot run in parallel, because each one reads
        /// the filtered rows above it.
        /// </summary>
        /// <param name="useAdjacent">Whether the pixel at <paramref name="x"/> has its neighbors at distance 1; it alternates from there.</param>
        /// <returns>The number of processed pixels, a multiple of eight.</returns>
        private static unsafe int FilterInteriorPixels(RawImageData imageData, int x, int y, bool useAdjacent, ushort threshold, ref long numHotpixels) {
            int width = imageData.Width;
            var thresholds = Vector128.Create(threshold);
            // Selects every other lane: the pixels with their neighbors at distance 1
            var adjacent = Vector128.Create(useAdjacent ? 0x0000FFFFu : 0xFFFF0000u).AsUInt16();
            int processed = 0;
            fixed (ushort* data = imageData.Data) {
                var row = data + (long)y * width + x;
                for (; x + processed + 8 <= width - 2; processed += 8) {
                    var p = row + processed;
                    var center = Vector128.Load(p);
                    var topLeft = Vector128.ConditionalSelect(adjacent, Vector128.Load(p - width - 1), Vector128.Load(p - 2 * width - 2));
                    var topRight = Vector128.ConditionalSelect(adjacent, Vector128.Load(p - width + 1), Vector128.Load(p - 2 * width + 2));
                    var bottomLeft = Vector128.ConditionalSelect(adjacent, Vector128.Load(p + width - 1), Vector128.Load(p + 2 * width - 2));
                    var bottomRight = Vector128.ConditionalSelect(adjacent, Vector128.Load(p + width + 1), Vector128.Load(p + 2 * width + 2));
                    // Median_5
                    var f = Vector128.Max(Vector128.Min(topLeft, topRight), Vector128.Min(bottomLeft, bottomRight));
                    var g = Vector128.Min(Vector128.Max(topLeft, topRight), Vector128.Max(bottomLeft, bottomRight));
                    var median = Vector128.Max(Vector128.Min(center, f), Vector128.Min(g, Vector128.Max(center, f)));
                    var hot = Vector128.GreaterThanOrEqual(Vector128.Max(median, center) - Vector128.Min(median, center), thresholds);
                    if (hot != Vector128<ushort>.Zero) {
                        Vector128.ConditionalSelect(hot, median, center).Store(p);
                        numHotpixels += BitOperations.PopCount(hot.ExtractMostSignificantBits());
                    }
                }
            }
            return processed;
        }

        private static ushort CalculateMedianPixel(RawImageData imageData, int x, int y, bool useAdjacent, ushort centerPixel) {
            var distance = useAdjacent ? 1 : 2;
            if (x < distance) {
                if (y < distance) {
                    // In the top-left corner
                    return Math.Min(centerPixel, imageData.GetPixel(x: x + distance, y: y + distance));
                } else if (y >= (imageData.Height - distance)) {
                    // In the bottom-left corner
                    return Math.Min(centerPixel, imageData.GetPixel(x: x + distance, y: y - distance));
                } else {
                    // Along left-edge
                    return Median_3(
                        centerPixel,
                        imageData.GetPixel(x: x + distance, y: y - distance),
                        imageData.GetPixel(x: x + distance, y: y + distance));
                }
            } else if (x >= (imageData.Width - distance)) {
                if (y < distance) {
                    // In the top-right corner
                    return Math.Min(centerPixel, imageData.GetPixel(x: x - distance, y: y + distance));
                } else if (y >= (imageData.Height - distance)) {
                    // In the bottom-right corner
                    return Math.Min(centerPixel, imageData.GetPixel(x: x - distance, y: y - distance));
                } else {
                    // Along right-edge
                    return Median_3(
                        centerPixel,
                        imageData.GetPixel(x: x - distance, y: y - distance),
                        imageData.GetPixel(x: x - distance, y: y + distance));
                }
            } else if (y < distance) {
                // Along top-edge
                return Median_3(
                    centerPixel,
                    imageData.GetPixel(x: x - distance, y: y + distance),
                    imageData.GetPixel(x: x + distance, y: y + distance));
            } else if (y >= (imageData.Height - distance)) {
                // Along bottom-edge
                return Median_3(
                    centerPixel,
                    imageData.GetPixel(x: x - distance, y: y - distance),
                    imageData.GetPixel(x: x + distance, y: y - distance));
            }

            // Edge and corner cases all accounted for. Now we can do a regular 5-way median
            return Median_5(
                centerPixel,
                imageData.GetPixel(x: x - distance, y: y - distance),
                imageData.GetPixel(x: x + distance, y: y - distance),
                imageData.GetPixel(x: x - distance, y: y + distance),
                imageData.GetPixel(x: x + distance, y: y + distance));
        }

        private static bool ApplyHotpixelFilter(RawImageData imageData, int x, int y, bool useAdjacent, int threshold) {
            var centerPixel = imageData.GetPixel(x: x, y: y);
            var medianPixelValue = CalculateMedianPixel(imageData, x: x, y: y, useAdjacent: useAdjacent, centerPixel: centerPixel);
            if (Math.Abs(medianPixelValue - centerPixel) >= threshold) {
                imageData.SetPixel(x: x, y: y, medianPixelValue);
                return true;
            }
            return false;
        }

        private static ushort Median_3(ushort a, ushort b, ushort c) {
            return Math.Max(Math.Min(a, b), Math.Min(c, Math.Max(a, b)));
        }

        private static ushort Median_5(ushort a, ushort b, ushort c, ushort d, ushort e) {
            ushort f = Math.Max(Math.Min(a, b), Math.Min(c, d)); // discards lowest from first 4
            ushort g = Math.Min(Math.Max(a, b), Math.Max(c, d)); // discards biggest from first 4
            return Median_3(e, f, g);
        }
    }
}