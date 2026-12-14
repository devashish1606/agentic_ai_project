"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        02. RACE CONDITIONS, LOCKS, DEADLOCKS & PROFILING (cProfile)          ║
╚══════════════════════════════════════════════════════════════════════════════╝

  RACE CONDITION: Two threads read-modify-write shared data without a Lock.
  DEADLOCK      : Thread 1 holds A & wants B; Thread 2 holds B & wants A.
                  FIX -> Always acquire locks in the SAME consistent order!
  PROFILING     : `cProfile` + `pstats` reveals real hotspots before tuning.

  -> Full visual guide: see `11_concurrency_threading_and_multiprocessing/THEORY.md`
"""

import cProfile
import io
import pstats
import threading
import time


# ==============================================================================
# 1. RACE CONDITION VS THREADING.LOCK
# ==============================================================================
class BankVault:
    def __init__(self):
        self.balance = 0
        self.lock = threading.Lock()

    def unsafe_deposit_many(self, times):
        for _ in range(times):
            # Force context switch between read and write to expose race condition!
            current = self.balance
            time.sleep(0)
            self.balance = current + 1

    def safe_deposit_many(self, times):
        for _ in range(times):
            with self.lock:  # Only 1 thread enters this critical section at a time
                current = self.balance
                self.balance = current + 1


def race_condition_demo():
    print("--- 1. Race Condition vs threading.Lock ---")
    vault_unsafe = BankVault()
    t1 = threading.Thread(target=vault_unsafe.unsafe_deposit_many, args=(5000,))
    t2 = threading.Thread(target=vault_unsafe.unsafe_deposit_many, args=(5000,))
    t1.start(); t2.start()
    t1.join(); t2.join()
    print(f"Unsafe balance (expected 10000): {vault_unsafe.balance}  <-- lost updates!")

    vault_safe = BankVault()
    t3 = threading.Thread(target=vault_safe.safe_deposit_many, args=(5000,))
    t4 = threading.Thread(target=vault_safe.safe_deposit_many, args=(5000,))
    t3.start(); t4.start()
    t3.join(); t4.join()
    print(f"Safe   balance (with Lock)   : {vault_safe.balance}  <-- exact!")


# ==============================================================================
# 2. DEADLOCK PREVENTION VIA CONSISTENT LOCK ORDERING
# ==============================================================================
def transfer_ordered(acc_a, acc_b, amount):
    """
    Prevent deadlock by ALWAYS locking the account with smaller `id()` first!
    Even if Thread 1 transfers A->B and Thread 2 transfers B->A simultaneously,
    both acquire locks in the exact same global order -> deadlock impossible.
    """
    first, second = (acc_a, acc_b) if id(acc_a) < id(acc_b) else (acc_b, acc_a)
    with first["lock"]:
        with second["lock"]:
            acc_a["balance"] -= amount
            acc_b["balance"] += amount


def deadlock_prevention_demo():
    print("\n--- 2. Deadlock-Free Ordered Locking ---")
    a = {"name": "A", "balance": 1000, "lock": threading.Lock()}
    b = {"name": "B", "balance": 1000, "lock": threading.Lock()}

    threads = [
        threading.Thread(target=transfer_ordered, args=(a, b, 100)),
        threading.Thread(target=transfer_ordered, args=(b, a, 50)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Final balances -> A={a['balance']}, B={b['balance']} (no deadlock!)")


# ==============================================================================
# 3. PROFILING WITH cProfile & pstats
# ==============================================================================
def slow_helper():
    return sum(i * i for i in range(50_000))


def fast_helper():
    return sum(range(100))


def workload():
    for _ in range(10):
        slow_helper()
        fast_helper()


def profiling_demo():
    print("\n--- 3. Profiling Hotspots with cProfile ---")
    profiler = cProfile.Profile()
    profiler.enable()
    workload()
    profiler.disable()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumtime")
    stats.print_stats(5)
    for line in stream.getvalue().splitlines()[:10]:
        print(" ", line)


def main():
    race_condition_demo()
    deadlock_prevention_demo()
    profiling_demo()


if __name__ == "__main__":
    main()
