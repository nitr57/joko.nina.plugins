#region "copyright"

/*
    Copyright © 2021 - 2026 George Hilios <ghilios+NINA@googlemail.com>

    This Source Code Form is subject to the terms of the Mozilla Public
    License, v. 2.0. If a copy of the MPL was not distributed with this
    file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#endregion "copyright"

using NINA.Core.Utility;
using System;
using System.Threading;
using System.Threading.Tasks;

namespace NINA.Joko.Plugins.HocusFocus.Utility {

    /// <summary>
    /// The threads the image analysis runs on (pins): a few background threads of its own, not the thread pool.
    /// <para>
    /// With <see cref="LimitedConcurrencyLevelTaskScheduler"/> as <see cref="ParallelExecution.SharedScheduler"/>, a
    /// thread pool thread that calls a <c>Parallel.For</c> bound to it does not take part in the loop: the scheduler
    /// runs tasks inline only on its own threads, so the caller waits while the loop runs on other thread pool
    /// threads. The re-analysis of a saved autofocus run starts 24 to 28 such callers at a time. On a 4-core box that
    /// parked about 40 thread pool threads, and every other user of the pool (the web servers, equipment polling)
    /// waited for a free one for up to 13 s.
    /// </para>
    /// <para>
    /// Here the shared scheduler is a <see cref="DedicatedThreadTaskScheduler"/>, and <see cref="Run(Func{Task})"/>
    /// starts the analysis of one image region on it. The caller of a bound parallel loop is then one of the
    /// scheduler's own threads and takes part in the loop, and no thread pool thread waits for it. One core is left
    /// to the rest of the process.
    /// </para>
    /// <para>
    /// The environment variable <c>PINS_HF_LANE=pool</c> restores the thread pool for both (to compare, or should the
    /// threads cause trouble).
    /// </para>
    /// </summary>
    public static class AnalysisLane {

        /// <summary>Environment variable; the value <c>pool</c> keeps the analysis on the thread pool.</summary>
        public const string SwitchVariable = "PINS_HF_LANE";

        /// <summary>False when <see cref="SwitchVariable"/> keeps the analysis on the thread pool.</summary>
        public static bool Enabled { get; } =
            !string.Equals(Environment.GetEnvironmentVariable(SwitchVariable)?.Trim(), "pool", StringComparison.OrdinalIgnoreCase);

        /// <summary>The scheduler for <see cref="ParallelExecution.SharedScheduler"/>.</summary>
        public static TaskScheduler CreateScheduler() {
            if (!Enabled) {
                Logger.Info($"HocusFocus: the image analysis runs on the thread pool ({SwitchVariable}=pool)");
                return new LimitedConcurrencyLevelTaskScheduler(Math.Max(1, Environment.ProcessorCount));
            }

            var threads = Math.Max(1, Environment.ProcessorCount - 1);
            Logger.Info($"HocusFocus: the image analysis runs on {threads} thread(s) of its own");
            return new DedicatedThreadTaskScheduler(threads, "HF analysis");
        }

        /// <summary>
        /// Starts <paramref name="function"/> like <see cref="Task.Run(Func{Task})"/>, but on the analysis threads:
        /// the function, and what follows its awaits, runs there.
        /// </summary>
        public static Task Run(Func<Task> function) {
            return Run(function, CancellationToken.None);
        }

        /// <summary>
        /// Starts <paramref name="function"/> like <see cref="Task.Run(Func{Task}, CancellationToken)"/>, but on the
        /// analysis threads. A token cancelled before the function started cancels the task without running it.
        /// </summary>
        public static Task Run(Func<Task> function, CancellationToken cancellationToken) {
            if (!Enabled) {
                return Task.Run(function, cancellationToken);
            }

            return Task.Factory
                .StartNew(function, cancellationToken, TaskCreationOptions.DenyChildAttach, ParallelExecution.SharedScheduler)
                .Unwrap();
        }
    }
}
