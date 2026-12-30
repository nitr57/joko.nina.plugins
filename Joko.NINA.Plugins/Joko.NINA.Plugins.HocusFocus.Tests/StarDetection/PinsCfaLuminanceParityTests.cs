using NINA.Core.Enum;
using NINA.Image.ImageData;
using NINA.Image.Interfaces;
using NINA.Joko.Plugins.HocusFocus.Interfaces;
using NINA.Joko.Plugins.HocusFocus.StarDetection;
using NINA.Joko.Plugins.HocusFocus.Utility;
using NUnit.Framework;
using OpenCvSharp;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Loader;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace NINA.Joko.Plugins.HocusFocus.Tests.StarDetection {

    /// <summary>
    /// The CFA branch of <c>StarDetector.PrepareSrcImageFromRenderedImage</c> on PI 'N' Stars, where
    /// <c>NINA.Performance.Image.CfaLuminance</c> replaces the second <c>ImageUtility.Debayer</c>, against the upstream
    /// path forced through <see cref="CvImageUtility.ForceUpstreamCfaLuminance"/>. The prepared source must match bit
    /// for bit, and so must every detection result. Ignored where <c>NINA.Performance</c> does not exist (N.I.N.A.).
    /// Where it exists, all tests fail if the plugin does not find <c>CfaLuminance</c>.
    /// </summary>
    [TestFixture]
    [NonParallelizable]
    public class PinsCfaLuminanceParityTests {

        private static readonly SensorType[] Patterns = {
            SensorType.RGGB, SensorType.RGBG, SensorType.GRGB, SensorType.GRBG,
            SensorType.GBGR, SensorType.GBRG, SensorType.BGRG, SensorType.BGGR
        };

        // The CFA hot-pixel filter needs at least 4 pixels in each direction
        private static readonly (int Width, int Height)[] Sizes = {
            (4, 4), (5, 4), (4, 5), (7, 9), (64, 65), (321, 241)
        };

        [OneTimeSetUp]
        public void RequirePinsCfaLuminance() {
            // Loaded without the plugin's own lookup, so that a mistake in that lookup fails the tests instead of skipping them
            try {
                Assembly.Load("NINA.Performance");
            } catch (FileNotFoundException) {
                Assert.Ignore("NINA.Performance does not exist here; it is part of PI 'N' Stars");
            }
            Assert.That(CvImageUtility.PinsCfaLuminanceAvailable, Is.True, "the plugin finds NINA.Performance.Image.CfaLuminance.CreateFloat");
        }

        private bool switchBeforeTest;

        [SetUp]
        public void SaveSwitch() {
            switchBeforeTest = CvImageUtility.ForceUpstreamCfaLuminance;
        }

        [TearDown]
        public void RestoreSwitch() {
            CvImageUtility.ForceUpstreamCfaLuminance = switchBeforeTest;
        }

        // PI 'N' Stars reads the same variable and also accepts only "1"
        [TestCase("1", true)]
        [TestCase("0", false)]
        [TestCase("true", false)]
        [TestCase(null, false)]
        public void LegacyImagePipelineVariable_SelectsTheUpstreamPathWhenThePluginLoads(string value, bool expectUpstream) {
            const string variable = "PINS_LEGACY_IMAGE_PIPELINE";
            var previous = Environment.GetEnvironmentVariable(variable);
            var context = new AssemblyLoadContext(nameof(LegacyImagePipelineVariable_SelectsTheUpstreamPathWhenThePluginLoads), isCollectible: true);
            try {
                Environment.SetEnvironmentVariable(variable, value);

                // A fresh copy of the plugin reads the variable in its static initializer, as when N.I.N.A. loads it
                var plugin = context.LoadFromAssemblyPath(typeof(CvImageUtility).Assembly.Location);
                var cvImageUtility = plugin.GetType(typeof(CvImageUtility).FullName, throwOnError: true);
                bool Read(string property) => (bool)cvImageUtility.GetProperty(property, BindingFlags.NonPublic | BindingFlags.Static).GetValue(null);

                Assert.Multiple(() => {
                    Assert.That(Read(nameof(CvImageUtility.PinsCfaLuminanceAvailable)), Is.True, "CfaLuminance is bound");
                    Assert.That(Read(nameof(CvImageUtility.ForceUpstreamCfaLuminance)), Is.EqualTo(expectUpstream), "upstream path forced");
                });
            } finally {
                Environment.SetEnvironmentVariable(variable, previous);
                context.Unload();
            }
        }

        private static IEnumerable<TestCaseData> PreparationCases() {
            foreach (var pattern in Patterns) {
                foreach (var (width, height) in Sizes) {
                    foreach (var bitDepth in new[] { 16, 12 }) {
                        yield return new TestCaseData(pattern, width, height, bitDepth);
                    }
                }
            }
        }

        [TestCaseSource(nameof(PreparationCases))]
        public void PreparedSource_IsBitIdenticalToTheUpstreamDebayer(SensorType pattern, int width, int height, int bitDepth) {
            var mosaic = Mosaic(width, height, bitDepth, seed: width * 7919 + height * 31 + bitDepth * 17 + (int)pattern);
            var original = (ushort[])mosaic.Clone();
            var image = Debayered(mosaic, width, height, bitDepth, pattern);
            var p = new StarDetectorParams();

            CvImageUtility.ForceUpstreamCfaLuminance = true;
            using var upstream = StarDetector.PrepareSrcImageFromRenderedImage(image, p, out var upstreamApplied, out var upstreamHotpixels);
            CvImageUtility.ForceUpstreamCfaLuminance = false;
            using var pins = StarDetector.PrepareSrcImageFromRenderedImage(image, p, out var pinsApplied, out var pinsHotpixels);

            Assert.Multiple(() => {
                Assert.That(upstreamApplied && pinsApplied, Is.True, "both runs take the CFA branch");
                Assert.That(upstreamHotpixels, Is.GreaterThan(0), "the mosaic exercises the hot-pixel filter");
                Assert.That(pinsHotpixels, Is.EqualTo(upstreamHotpixels), "hot-pixel count");
                Assert.That(pins.Type(), Is.EqualTo(upstream.Type()), "Mat type");
                Assert.That(pins.Size(), Is.EqualTo(upstream.Size()), "Mat size");
                Assert.That(image.RawImageData.Data.FlatArray, Is.EqualTo(original), "the RAW data is unchanged");
            });
            AssertBitIdentical(upstream, pins, width);
        }

        [TestCase(SensorType.RGGB, 64, 65)]
        [TestCase(SensorType.GRBG, 321, 241)]
        [TestCase(SensorType.BGGR, 7, 9)]
        public void DebayeredLuminanceMat_IsBitIdenticalToTheUpstreamDebayer(SensorType pattern, int width, int height) {
            var image = Debayered(Mosaic(width, height, 16, seed: width + height), width, height, bitDepth: 16, pattern);

            CvImageUtility.ForceUpstreamCfaLuminance = true;
            using var upstream = RenderedImageLoading.ToDebayeredLuminanceMat(image);
            CvImageUtility.ForceUpstreamCfaLuminance = false;
            using var pins = RenderedImageLoading.ToDebayeredLuminanceMat(image);

            Assert.That(pins.Size(), Is.EqualTo(upstream.Size()));
            AssertBitIdentical(upstream, pins, width);
        }

        [TestCase(SensorType.RGGB)]
        [TestCase(SensorType.GBRG)]
        public void Detection_IsIdenticalInTheFullFrameAndInEveryInspectorRegion(SensorType pattern) {
            const int width = StarDetectorEquivalence.SmallFieldWidth;
            const int height = StarDetectorEquivalence.SmallFieldHeight;
            var image = Debayered(BayerStarField(pattern), width, height, bitDepth: 16, pattern);
            foreach (var region in InspectorRegions()) {
                CvImageUtility.ForceUpstreamCfaLuminance = true;
                var upstream = ExactSignature(Detect(image, region));
                CvImageUtility.ForceUpstreamCfaLuminance = false;
                var pins = ExactSignature(Detect(image, region));

                Assert.That(upstream, Does.Not.StartWith("count=0"), $"region {region.Index} finds stars");
                Assert.That(pins, Is.EqualTo(upstream), $"region {region.Index}");
            }
        }

        [TestCase(6, false)]
        [TestCase(7, true)]
        public async Task FourFrameReplay_MatchesSequentialDetection(int regionCount, bool modelPsf) {
            var images = Enumerable.Range(0, 4).Select(_ => Debayered(BayerStarField(SensorType.RGGB),
                StarDetectorEquivalence.SmallFieldWidth, StarDetectorEquivalence.SmallFieldHeight, 16, SensorType.RGGB)).ToArray();
            var sensor = new StarDetectionRegion(new RatioRect(0, 0, 1, 1), index: 6);
            var regions = InspectorRegions().Append(sensor).Take(regionCount).ToArray();

            async Task<string> Measure(IRenderedImage image, StarDetectionRegion region) {
                var p = StarDetectorEquivalence.StandardParams();
                p.Region = region;
                p.ModelPSF = modelPsf;
                return ExactSignature(await new StarDetector(new AlglibAPI()).Detect(image, p, null, CancellationToken.None));
            }

            var expected = new List<string>();
            foreach (var region in regions) {
                expected.Add(await Measure(images[0], region));
            }

            var tasks = images.SelectMany(image => regions.Select(region => Task.Factory.StartNew(
                () => Measure(image, region), CancellationToken.None,
                TaskCreationOptions.DenyChildAttach, ParallelExecution.SharedScheduler).Unwrap()));
            var actual = await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(30));

            Assert.That(actual, Is.EqualTo(images.SelectMany(_ => expected)));
        }

        private static StarDetectionRegion[] InspectorRegions() {
            var third = 1.0 / 3.0;
            return new[] {
                StarDetectionRegion.Full,
                new StarDetectionRegion(new RatioRect(third, third, third, third), index: 1),
                new StarDetectionRegion(new RatioRect(0, 0, third, third), index: 2),
                new StarDetectionRegion(new RatioRect(1 - third, 0, third, third), index: 3),
                new StarDetectionRegion(new RatioRect(0, 1 - third, third, third), index: 4),
                new StarDetectionRegion(new RatioRect(1 - third, 1 - third, third, third), index: 5)
            };
        }

        private static HocusFocusStarDetectorResult Detect(IRenderedImage image, StarDetectionRegion region) {
            var p = StarDetectorEquivalence.StandardParams();
            p.ModelPSF = true;
            p.Region = region;
            return new StarDetector(new AlglibAPI()).Detect(image, p, null, CancellationToken.None).GetAwaiter().GetResult();
        }

        private static IDebayeredImage Debayered(ushort[] mosaic, int width, int height, int bitDepth, SensorType pattern) {
            var imageData = new BaseImageData(mosaic, width, height, bitDepth, isBayered: true, new ImageMetaData(), null, new global::NINA.Image.ImageAnalysis.StarDetection(), null);
            return imageData.RenderImage().Debayer(saveColorChannels: false, saveLumChannel: false, bayerPattern: pattern);
        }

        /// <summary>Noise and a gradient with isolated and adjacent hot pixels, cold pixels, values near the default
        /// hot-pixel threshold, and a saturated row.</summary>
        private static ushort[] Mosaic(int width, int height, int bitDepth, int seed) {
            var rng = new Random(seed);
            var max = (1 << bitDepth) - 1;
            var threshold = (int)(new StarDetectorParams().HotpixelThreshold * (1 << bitDepth));
            var mosaic = new ushort[width * height];
            for (var y = 0; y < height; ++y) {
                for (var x = 0; x < width; ++x) {
                    mosaic[y * width + x] = (ushort)Math.Min(max, (x * 37 + y * 53) % (max / 4) + rng.Next(0, 64));
                }
            }

            for (var i = 0; i < Math.Max(2, width * height / 200); ++i) {
                var x = rng.Next(width);
                var y = rng.Next(height);
                mosaic[y * width + x] = (ushort)max;
                if (x + 1 < width) {
                    mosaic[y * width + x + 1] = (ushort)max;
                }
                mosaic[rng.Next(mosaic.Length)] = 0;
                var near = rng.Next(mosaic.Length);
                mosaic[near] = (ushort)Math.Clamp(mosaic[near] + threshold + rng.Next(-1, 2), 0, max);
            }

            Array.Fill(mosaic, (ushort)max, (height / 2) * width, width);
            return mosaic;
        }

        /// <summary>The equivalence oracle's star field seen through the CFA, with planted hot pixels.</summary>
        private static ushort[] BayerStarField(SensorType pattern) {
            using var field = StarDetectorEquivalence.BuildSmallField();
            field.GetArray(out float[] luminance);
            var width = StarDetectorEquivalence.SmallFieldWidth;
            var mosaic = new ushort[luminance.Length];
            var greenFirst = pattern == SensorType.GBRG || pattern == SensorType.GRBG;
            for (var i = 0; i < mosaic.Length; ++i) {
                var x = i % width;
                var y = i / width;
                var gain = ((x + y) % 2 == 0) == greenFirst ? 1.0 : (y % 2 == 0 ? 0.55 : 0.40);
                mosaic[i] = (ushort)Math.Clamp(Math.Round(luminance[i] * 65536.0 * gain), 0, ushort.MaxValue);
            }

            var rng = new Random(4242);
            for (var i = 0; i < 40; ++i) {
                mosaic[(8 + rng.Next(width - 16)) * width + 8 + rng.Next(width - 16)] = 20000;
            }
            return mosaic;
        }

        private static void AssertBitIdentical(Mat expected, Mat actual, int width) {
            expected.GetArray(out float[] expectedSamples);
            actual.GetArray(out float[] actualSamples);
            for (var i = 0; i < expectedSamples.Length; ++i) {
                var expectedBits = BitConverter.SingleToInt32Bits(expectedSamples[i]);
                var actualBits = BitConverter.SingleToInt32Bits(actualSamples[i]);
                if (expectedBits != actualBits) {
                    Assert.Fail($"sample ({i % width}, {i / width}): upstream 0x{expectedBits:X8}, pins 0x{actualBits:X8}");
                }
            }
        }

        /// <summary><see cref="StarDetectorEquivalence.Signature"/> plus the exact bits of every per-star measurement.</summary>
        private static string ExactSignature(HocusFocusStarDetectorResult result) {
            var sb = new StringBuilder(StarDetectorEquivalence.Signature(result));
            foreach (var s in (result.DetectedStars ?? new List<Star>()).OrderBy(s => s.Center.Y).ThenBy(s => s.Center.X)) {
                sb.Append(Bits(s.Center.X)).Append(Bits(s.Center.Y)).Append(Bits(s.HFR)).Append(Bits(s.Background))
                  .Append(Bits(s.MeanBrightness)).Append(Bits(s.PeakBrightness)).Append(' ').Append(s.StarBoundingBox);
                if (s.PSF != null) {
                    sb.Append(Bits(s.PSF.FWHMx)).Append(Bits(s.PSF.FWHMy)).Append(Bits(s.PSF.Eccentricity))
                      .Append(Bits(s.PSF.ThetaRadians)).Append(Bits(s.PSF.RSquared));
                }
                sb.AppendLine();
            }
            return sb.ToString();
        }

        private static string Bits(double value) =>
            " " + BitConverter.DoubleToInt64Bits(value).ToString("X16", CultureInfo.InvariantCulture);
    }
}
