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
using NINA.Joko.Plugins.HocusFocus.Utility;
using OpenCvSharp;
using System.Buffers;
using static NINA.Joko.Plugins.HocusFocus.Utility.CvImageUtility;
using Size = OpenCvSharp.Size;

namespace NINA.Joko.Plugins.HocusFocus.Tests.Utility {

    /// <summary>
    /// The star detector's image functions in <see cref="CvImageUtility"/> and <see cref="HotpixelFiltering"/> as they were
    /// before their optimization: copied unchanged, only the CV_16U branch of CalculateStatistics_Histogram is left out.
    /// They are the oracle of <see cref="DetectionKernelEquivalenceTests"/>. When one of them changes upstream, copy the
    /// new version here and adapt the optimized one until the tests pass.
    /// </summary>
    internal static class ReferenceDetectionKernels {

        public static Mat ToOpenCVMat(ushort[] imageArray, int bpp, int width, int height) {
            var data = new Mat(new Size(width, height), MatType.CV_32F);
            var scalingRatio = (float)(1 << bpp);
            unsafe {
                var numPixels = width * height;
                var dest = (float*)data.DataPointer;
                fixed (ushort* src = imageArray) {
                    var srcPtr = src;
                    for (int i = 0; i < numPixels; ++i) {
                        *(dest++) = *(srcPtr++) / scalingRatio;
                    }
                }
            }
            return data;
        }

        public static Mat ConvolveGaussian(Mat src, Mat dst, int kernelSize, double sigma = -1.0d) {
            if (kernelSize < 3 || kernelSize % 2 == 0) {
                throw new ArgumentException("kernelSize must be a positive odd number greater than 1", "kernelSize");
            }
            if (src.Type() != MatType.CV_32F) {
                throw new ArgumentException("Only CV_32F supported");
            }
            if (src.Size() != dst.Size() || src.Type() != dst.Type()) {
                dst.Create(src.Size(), src.Type());
            }

            if (sigma <= 0.0) {
                sigma = 0.159758 * kernelSize;
            }

            using (var normalizedKernel = Cv2.GetGaussianKernel(kernelSize, sigma, ktype: MatType.CV_64F)) {
                Cv2.SepFilter2D(src, dst, src.Type(), normalizedKernel, normalizedKernel, borderType: BorderTypes.Reflect);
            }
            return dst;
        }

        public static CvImageStatistics CalculateStatistics_Histogram(
            Mat image,
            bool useLogHistogram = true,
            Ranged? valueRange = null,
            Rect? rect = null,
            CvImageStatisticsFlags flags = CvImageStatisticsFlags.All) {
            if (image.Type() != MatType.CV_32F) {
                throw new ArgumentException("Only CV_32F supported");
            }

            var result = new CvImageStatistics();
            int numBuckets = 1 << 16;
            var histogram = ArrayPool<uint>.Shared.Rent(numBuckets);
            try {
                Array.Clear(histogram, 0, numBuckets);
                var bucketLowerBounds = new double[numBuckets];
                double firstLogValue = Math.Log(1.0 / numBuckets / 2.0); // Pick a starting lower bound close enough to 0 to be a useful precision
                double logBucketSize = (0.0 - firstLogValue) / numBuckets; // Last bucket is ln(1) = 0

                if (useLogHistogram) {
                    bucketLowerBounds[0] = 0;
                    double nextLogValue = firstLogValue;
                    for (int i = 1; i < numBuckets; ++i) {
                        bucketLowerBounds[i] = Math.Exp(nextLogValue);
                        nextLogValue += logBucketSize;
                    }
                } else {
                    for (int i = 0; i < numBuckets; ++i) {
                        bucketLowerBounds[i] = (double)i / numBuckets;
                    }
                }

                long numPixels = 0L;
                var height = rect.HasValue ? rect.Value.Height : image.Height;
                var width = rect.HasValue ? rect.Value.Width : image.Width;
                unsafe {
                    var imageData = (float*)image.DataPointer;
                    var dataRowSizeBytes = width * sizeof(float);
                    var data = (float*)image.DataPointer;
                    var rowStride = image.Width - width;
                    var startX = rect.HasValue ? rect.Value.X : 0;
                    var startY = rect.HasValue ? rect.Value.Y : 0;
                    var p = data + startY * image.Width + startX;
                    if (valueRange.HasValue) {
                        var valueRangeValue = valueRange.Value;
                        for (int row = 0; row < height; ++row) {
                            for (int col = 0; col < width; ++col) {
                                var pixelValue = (double)*(p++);
                                if (pixelValue < valueRangeValue.Start || pixelValue >= valueRangeValue.End) {
                                    continue;
                                }
                                int bucketIndex;
                                if (useLogHistogram) {
                                    var logValue = Math.Log(pixelValue);
                                    bucketIndex = (int)Math.Ceiling((logValue - firstLogValue) / logBucketSize);
                                } else {
                                    bucketIndex = (int)Math.Floor(pixelValue * numBuckets);
                                }
                                if (bucketIndex < 0) bucketIndex = 0;
                                if (bucketIndex >= numBuckets) bucketIndex = numBuckets - 1;
                                ++histogram[bucketIndex];
                                ++numPixels;
                            }
                            p += rowStride;
                        }
                    } else {
                        // Keep the hot path for computing statistics without bounds fast
                        for (int row = 0; row < height; ++row) {
                            for (int col = 0; col < width; ++col) {
                                var pixelValue = (double)*(p++);
                                int bucketIndex;
                                if (useLogHistogram) {
                                    var logValue = Math.Log(pixelValue);
                                    bucketIndex = (int)Math.Ceiling((logValue - firstLogValue) / logBucketSize);
                                } else {
                                    bucketIndex = (int)Math.Floor(pixelValue * numBuckets);
                                }
                                if (bucketIndex < 0) bucketIndex = 0;
                                if (bucketIndex >= numBuckets) bucketIndex = numBuckets - 1;
                                ++histogram[bucketIndex];
                            }
                            p += rowStride;
                        }
                        numPixels = height * width;
                    }
                }

                if (flags.HasFlag(CvImageStatisticsFlags.MAD) || flags.HasFlag(CvImageStatisticsFlags.Median)) {
                    var targetMedianCount = numPixels / 2.0d;
                    uint currentCount = 0;
                    int medianPosition = -1;
                    for (int i = 0; i < numBuckets; ++i) {
                        currentCount += histogram[i];
                        // Ignore the case where we land directly in the middle of an even count array. This is already an approximation anyways, so it's not worth the complexity
                        if (currentCount >= targetMedianCount) {
                            // Interpolate within the bucket containing the median
                            var interpolationRatio = (currentCount - targetMedianCount) / histogram[i];
                            // Handle the case where the median is within the last bucket
                            var nextBucket = i < (numBuckets - 1) ? bucketLowerBounds[i + 1] : 1.0d;
                            var thisBucket = bucketLowerBounds[i];
                            result.Median = thisBucket + (nextBucket - thisBucket) * interpolationRatio;
                            medianPosition = i;
                            break;
                        }
                    }

                    // MAD
                    if (flags.HasFlag(CvImageStatisticsFlags.MAD)) {
                        int upIndex = medianPosition;
                        int downIndex = medianPosition - 1;
                        currentCount = 0;
                        while (true) {
                            var upDistance = upIndex < numBuckets ? Math.Abs(bucketLowerBounds[upIndex] - result.Median) : double.MaxValue;
                            var downDistance = downIndex >= 0 ? Math.Abs(bucketLowerBounds[downIndex] - result.Median) : double.MaxValue;
                            int chosenIndex;
                            if (upDistance <= downDistance) {
                                chosenIndex = upIndex++;
                            } else {
                                chosenIndex = downIndex--;
                            }

                            currentCount += histogram[chosenIndex];
                            if (currentCount >= targetMedianCount) {
                                result.MAD = Math.Abs(bucketLowerBounds[chosenIndex] - result.Median);
                                break;
                            }
                        }
                    }
                }

                if (flags.HasFlag(CvImageStatisticsFlags.Mean) || flags.HasFlag(CvImageStatisticsFlags.StdDev)) {
                    // Mean
                    double pixelTotal = 0d;
                    for (int i = 0; i < numBuckets; ++i) {
                        pixelTotal += histogram[i] * bucketLowerBounds[i];
                    }
                    result.Mean = pixelTotal / numPixels;

                    // Variance
                    if (flags.HasFlag(CvImageStatisticsFlags.StdDev)) {
                        double sse = 0d;
                        for (int i = 0; i < numBuckets; ++i) {
                            var error = bucketLowerBounds[i] - result.Mean;
                            sse += histogram[i] * (error * error);
                        }
                        double variance = sse / (numPixels - 1);
                        result.StdDev = Math.Sqrt(variance);
                    }
                }
                return result;
            } finally {
                ArrayPool<uint>.Shared.Return(histogram);
            }
        }

        public static KappaSigmaNoiseEstimateResult KappaSigmaNoiseEstimate(Mat image, double clippingMultipler = 3.0d, double allowedError = 0.00001, int maxIterations = 5) {
            // NOTE: This algorithm could be sped up by building a log histogram. Consider this if performance becomes problematic
            if (image.Type() != MatType.CV_32F) {
                throw new ArgumentException("Only CV_32F supported");
            }

            using (var backgroundMaskMat = new Mat()) {
                int numPixels = image.Rows * image.Cols;
                var threshold = float.MaxValue;
                var lastSigma = 1.0d;
                var lastBackgroundMean = 1.0d;
                int numIterations = 0;

                while (numIterations < maxIterations) {
                    // Exclude zero/negative pixels from the very first iteration too — calibrated/stacked
                    // frames can carry exact-zero borders that would otherwise bias the initial mean/σ
                    // (accuracy analysis F13). threshold starts at float.MaxValue, so iteration 0 keeps
                    // every positive finite pixel.
                    Cv2.InRange(image, float.Epsilon, threshold - float.Epsilon, backgroundMaskMat);

                    Cv2.MeanStdDev(image, out var meanScalar, out var sigmaScalar, backgroundMaskMat);
                    var sigma = sigmaScalar.ToDouble();
                    var mean = meanScalar.ToDouble();
                    if (++numIterations > 1) {
                        // NOTE: PixInsight treats this as an absolute difference rather than a percent change. That makes it faster, but less accurate
                        var sigmaConvergenceError = Math.Abs(sigma - lastSigma);
                        if (sigmaConvergenceError <= allowedError) {
                            lastSigma = sigma;
                            break;
                        }
                    }
                    threshold = (float)(mean + clippingMultipler * sigma);
                    lastSigma = sigma;
                    lastBackgroundMean = mean;
                }

                return new KappaSigmaNoiseEstimateResult() {
                    Sigma = lastSigma,
                    BackgroundMean = lastBackgroundMean,
                    NumIterations = numIterations
                };
            }
        }

        private const double MadToSigma = 1.4826d;

        public static LocalBackgroundGrid ComputeLocalBackgroundGrid(Mat image, int blockSize, float sigmaFloor) {
            if (image == null) {
                throw new ArgumentNullException(nameof(image));
            }
            if (image.Type() != MatType.CV_32F) {
                throw new ArgumentException("Only CV_32F supported");
            }
            if (blockSize <= 0) {
                throw new ArgumentException("blockSize must be positive", nameof(blockSize));
            }

            int width = image.Cols;
            int height = image.Rows;
            int gridCols = (width + blockSize - 1) / blockSize;
            int gridRows = (height + blockSize - 1) / blockSize;
            var median = new float[gridRows * gridCols];
            var sigma = new float[gridRows * gridCols];
            IntPtr dataPtr = image.Data;
            long step = image.Step();

            Parallel.For(0, gridRows, blockRow => {
                var buf = new float[blockSize * blockSize];
                var dev = new float[blockSize * blockSize];
                int y0 = blockRow * blockSize;
                int y1 = Math.Min(y0 + blockSize, height);
                for (int blockCol = 0; blockCol < gridCols; ++blockCol) {
                    int x0 = blockCol * blockSize;
                    int x1 = Math.Min(x0 + blockSize, width);

                    int count = 0;
                    unsafe {
                        var basePtr = (byte*)dataPtr;
                        for (int y = y0; y < y1; ++y) {
                            var rowPtr = (float*)(basePtr + (long)y * step);
                            for (int x = x0; x < x1; ++x) {
                                buf[count++] = rowPtr[x];
                            }
                        }
                    }

                    Array.Sort(buf, 0, count);
                    float med = buf[count >> 1];
                    for (int i = 0; i < count; ++i) {
                        dev[i] = Math.Abs(buf[i] - med);
                    }
                    Array.Sort(dev, 0, count);
                    float sig = (float)(dev[count >> 1] * MadToSigma);
                    if (sig < sigmaFloor) {
                        sig = sigmaFloor;
                    }

                    int gi = blockRow * gridCols + blockCol;
                    median[gi] = med;
                    sigma[gi] = sig;
                }
            });

            return new LocalBackgroundGrid(gridRows, gridCols, blockSize, median, sigma);
        }

        public static long HotpixelFilterWithThresholding(Mat m, double threshold) {
            using (var blurred = new Mat())
            using (var diff = new Mat()) {
                long numHotpixels;
                Cv2.MedianBlur(m, blurred, 3);
                Cv2.Absdiff(m, blurred, diff);
                using (var mask = new Mat()) {
                    Cv2.Threshold(diff, mask, threshold, 1.0, ThresholdTypes.Binary);
                    numHotpixels = Cv2.CountNonZero(mask);
                    mask.ConvertTo(mask, MatType.CV_8UC1, 255);
                    Cv2.CopyTo(blurred, m, mask);
                    return numHotpixels;
                }
            }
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
                    if (ApplyHotpixelFilter(imageData, x: x, y: y, useAdjacent: useAdjacent, threshold: intThreshold)) {
                        ++numHotpixels;
                    }
                    useAdjacent = !useAdjacent;
                }
            }
            return numHotpixels;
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
