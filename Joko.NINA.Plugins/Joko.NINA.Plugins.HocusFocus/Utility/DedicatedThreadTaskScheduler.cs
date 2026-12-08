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
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace NINA.Joko.Plugins.HocusFocus.Utility {

    /// <summary>
    /// A <see cref="TaskScheduler"/> that runs its tasks on a fixed number of background threads of its own, and on
    /// no thread pool thread. It has the rules of <see cref="LimitedConcurrencyLevelTaskScheduler"/> (at most
    /// <see cref="MaximumConcurrencyLevel"/> tasks at a time; a task is run inline only on one of the scheduler's own
    /// threads), but its work does not occupy thread pool workers, which the rest of the process (the web servers,
    /// equipment polling) needs while a long analysis runs.
    /// <para>
    /// The threads start when tasks are queued and end after <see cref="IdleTimeout"/> without work.
    /// </para>
    /// </summary>
    public sealed class DedicatedThreadTaskScheduler : TaskScheduler {

        /// <summary>How long a thread without work waits for the next task before it ends.</summary>
        public static readonly TimeSpan IdleTimeout = TimeSpan.FromSeconds(30);

        // The scheduler the current thread works for; null on every other thread.
        [ThreadStatic]
        private static DedicatedThreadTaskScheduler _currentThreadScheduler;

        // The tasks to be executed. Also the lock for the fields below.
        private readonly LinkedList<Task> _tasks = new LinkedList<Task>();

        private readonly int _maxThreads;
        private readonly string _threadName;

        // Threads that are running or starting.
        private int _threads;

        // Number for the name of the next thread.
        private int _threadsStarted;

        /// <param name="maxThreads">The number of threads, and with it the most tasks that run at a time.</param>
        /// <param name="threadName">Name of the threads, followed by a number. Linux shows 15 characters of it.</param>
        public DedicatedThreadTaskScheduler(int maxThreads, string threadName) {
            if (maxThreads < 1) {
                throw new ArgumentOutOfRangeException(nameof(maxThreads));
            }

            _maxThreads = maxThreads;
            _threadName = threadName ?? throw new ArgumentNullException(nameof(threadName));
        }

        /// <summary>Gets the maximum concurrency level supported by this scheduler.</summary>
        public sealed override int MaximumConcurrencyLevel => _maxThreads;

        /// <summary>Queues a task to the scheduler.</summary>
        protected sealed override void QueueTask(Task task) {
            lock (_tasks) {
                _tasks.AddLast(task);

                // One more thread per queued task until all run. A thread that waits for work is woken by the pulse.
                if (_threads < _maxThreads) {
                    StartThread();
                }

                Monitor.Pulse(_tasks);
            }
        }

        /// <summary>Attempts to execute the specified task on the current thread.</summary>
        protected sealed override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued) {
            // Only on this scheduler's own threads: anywhere else it would run more than MaximumConcurrencyLevel tasks
            if (_currentThreadScheduler != this) {
                return false;
            }

            if (taskWasPreviouslyQueued && !TryDequeue(task)) {
                return false;
            }

            return TryExecuteTask(task);
        }

        /// <summary>Attempts to remove a previously scheduled task from the scheduler.</summary>
        protected sealed override bool TryDequeue(Task task) {
            lock (_tasks) {
                return _tasks.Remove(task);
            }
        }

        /// <summary>Gets the tasks currently scheduled on this scheduler (for debuggers).</summary>
        protected sealed override IEnumerable<Task> GetScheduledTasks() {
            bool lockTaken = false;
            try {
                Monitor.TryEnter(_tasks, ref lockTaken);
                if (!lockTaken) {
                    throw new NotSupportedException();
                }

                return new List<Task>(_tasks);
            } finally {
                if (lockTaken) {
                    Monitor.Exit(_tasks);
                }
            }
        }

        // Caller holds the lock.
        private void StartThread() {
            var thread = new Thread(ProcessTasks) {
                IsBackground = true,
                Name = $"{_threadName} {++_threadsStarted}"
            };

            _threads++;
            try {
                thread.Start();
            } catch {
                _threads--;
                throw;
            }
        }

        private void ProcessTasks() {
            _currentThreadScheduler = this;
            try {
                while (true) {
                    Task task;
                    lock (_tasks) {
                        var waitedInVain = false;
                        while (_tasks.Count == 0) {
                            if (waitedInVain) {
                                // Decided under the lock, so a task queued from now on starts a new thread
                                _threads--;
                                return;
                            }

                            waitedInVain = !Monitor.Wait(_tasks, IdleTimeout);
                        }

                        task = _tasks.First.Value;
                        _tasks.RemoveFirst();
                    }

                    // A task's own exception stays in the task
                    TryExecuteTask(task);
                }
            } catch (Exception ex) {
                // An exception that left the thread would end the process
                lock (_tasks) {
                    _threads--;
                }

                Logger.Error($"The thread '{Thread.CurrentThread.Name}' of the analysis scheduler ended with an error", ex);
            }
        }
    }
}
