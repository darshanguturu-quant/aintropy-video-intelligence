# AIntropy Video Intelligence Worktree Guide
## Isolated Multi-Agent Git Worktree Workflow

| Worktree Attribute | Specification |
|---|---|
| **Repository Root** | `c:\Users\sreej\Downloads\aintropy-video-intelligence` |
| **Integration Branch** | `main` |
| **Isolation Model** | Independent Git Worktrees in Sibling Directories |
| **Agent Concurrency** | Exactly 1 Agent per Worktree (Strict Isolation) |
| **Last Updated** | October 2026 |

---

## 1. Worktree Directory & Branch Topology

All five assignment tasks operate in isolated worktree working directories located adjacent to the main repository. Each worktree is bound to its own dedicated feature branch:

| Task # | Task Name | Working Directory | Dedicated Branch | Scope / Primary Modules |
|---|---|---|---|---|
| **Main** | Integration Master | `aintropy-video-intelligence/` | `main` | Pipeline integration, `run.yaml`, unified CLI |
| **Task 1** | Video Type Classifier | `../aintropy-task1` | `task-1-classifier` | `src/classifier/`, `src/profiler.py`, `tests/test_*stage*` |
| **Task 2** | User Intent Classifier | `../aintropy-task2` | `task-2-intent` | `src/intent/`, `tests/test_intent.py` |
| **Task 3** | Lossy Video Conversion | `../aintropy-task3` | `task-3-conversion` | `src/transcoder/`, `derived/`, `tests/test_transcoder.py` |
| **Task 4** | Intelligent Video Chunking | `../aintropy-task4` | `task-4-chunking` | `src/chunker/`, `tests/test_chunker.py` |
| **Task 5** | Retrieval Benchmark Builder | `../aintropy-task5` | `task-5-benchmark` | `src/benchmark/`, `tests/test_benchmark.py` |

---

## 2. Core Isolation Rules

1. **One Agent per Worktree**: Never execute multiple concurrent agents or conflicting tasks in the same working directory.
2. **Dedicated Branch Rule**: Each worktree has checked out its own task branch. Never check out `main` inside a task worktree.
3. **No Cross-Task Modification**:
   - Worktree 1 modifies only `src/classifier/` and its unit tests.
   - Worktree 2 modifies only `src/intent/` and its unit tests.
   - Worktree 3 modifies only `src/transcoder/` and its unit tests.
   - Worktree 4 modifies only `src/chunker/` and its unit tests.
   - Worktree 5 modifies only `src/benchmark/` and its unit tests.
4. **Shared File Governance**:
   - `src/main.py`, `run.yaml`, and `problem.md` are shared coordination files.
   - When adding CLI commands, each task branch adds its isolated CLI subcommands without altering other subcommands.
   - Merging to `main` resolves any non-overlapping dispatch hooks cleanly.

---

## 3. Independent Task Development Workflow

### Step 3.1: Navigate to the Dedicated Worktree
```powershell
# Example for Task 1
cd C:\Users\sreej\Downloads\aintropy-task1

# Example for Task 2
cd C:\Users\sreej\Downloads\aintropy-task2

# Example for Task 3
cd C:\Users\sreej\Downloads\aintropy-task3

# Example for Task 4
cd C:\Users\sreej\Downloads\aintropy-task4

# Example for Task 5
cd C:\Users\sreej\Downloads\aintropy-task5
```

### Step 3.2: Verify Branch and Clean Worktree State
```powershell
git status
git branch --show-current
```
Confirm you are on `task-<N>-<name>` before making modifications.

### Step 3.3: Implement and Test Locally
Run task-specific tests without interference from unfinished peer tasks:
```powershell
# Task 1
pytest tests/test_profiler.py tests/test_stage1.py tests/test_stage2.py tests/test_cascade.py tests/test_baselines.py -v

# Task 2
pytest tests/test_intent.py -v

# Task 3
pytest tests/test_transcoder.py -v

# Task 4
pytest tests/test_chunker.py -v

# Task 5
pytest tests/test_benchmark.py -v
```

### Step 3.4: Commit Changes to the Dedicated Branch
```powershell
git add src/<task_dir>/ tests/<task_tests>.py
git commit -m "feat(task-<N>): implement and validate <feature_description>"
```

---

## 4. Integration & Merging Procedure

All integration occurs in the primary repository (`aintropy-video-intelligence/`) on the `main` branch.

### Step 4.1: Switch to the Main Repository
```powershell
cd C:\Users\sreej\Downloads\aintropy-video-intelligence
git checkout main
git status
```

### Step 4.2: Merge Task Branches Sequentially
Merge each validated task branch into `main`:
```powershell
# Merge Task 1
git merge --no-ff task-1-classifier -m "integrate: merge task-1-classifier into main"

# Merge Task 2
git merge --no-ff task-2-intent -m "integrate: merge task-2-intent into main"

# Merge Task 3
git merge --no-ff task-3-conversion -m "integrate: merge task-3-conversion into main"

# Merge Task 4
git merge --no-ff task-4-chunking -m "integrate: merge task-4-chunking into main"

# Merge Task 5
git merge --no-ff task-5-benchmark -m "integrate: merge task-5-benchmark into main"
```

### Step 4.3: Resolving Merge Conflicts
If multiple task branches touch shared files (such as `src/main.py` CLI parser or `run.yaml`):
1. Open the conflicted file (`git status` shows `both modified`).
2. Keep both task registrations (e.g. preserve Task 1 `predict-type` alongside Task 4 `chunk-video`).
3. Stage and complete the merge:
   ```powershell
   git add src/main.py
   git commit -m "chore(merge): resolve CLI dispatch integration conflicts"
   ```

### Step 4.4: Rebase Task Branches with Main Updates (Optional / Recommended)
To pull shared integration updates back into active worktrees:
```powershell
cd C:\Users\sreej\Downloads\aintropy-task<N>
git merge main
# or
git rebase main
```

---

## 5. Post-Integration Full Validation

After all task branches are merged into `main`, validate the integrated platform:

### 5.1 Run Full Test Suite
```powershell
cd C:\Users\sreej\Downloads\aintropy-video-intelligence
pytest tests/ -v
```

### 5.2 Validate Grader Bot Entrypoint
Ensure `run.yaml` executes all setup, benchmark, and test commands non-interactively:
```powershell
# Verify CLI help dispatch
python src/main.py --help

# Verify specific commands
python src/main.py benchmark-classifier-cascade --json
python src/main.py route-query --query "Show me the penalty kick" --json
python src/main.py analyze-conversion --video artifacts/synthetic_dataset/test/sports_test_0.mp4 --dry-run
python src/main.py chunk-video --video artifacts/synthetic_dataset/test/sports_test_0.mp4 --type sports
python src/main.py build-benchmark --dry-run
```

---

## 6. Worktree Management Commands

| Operation | Command |
|---|---|
| List all active worktrees | `git worktree list` |
| Prune stale worktree metadata | `git worktree prune` |
| Lock worktree against pruning | `git worktree lock ../aintropy-task1 --reason "active development"` |
| Unlock worktree | `git worktree unlock ../aintropy-task1` |
| Safely remove a finished worktree | `git worktree remove ../aintropy-task1` |
