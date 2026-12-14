# 并行开发工作规范：git worktree + git flow

（2026-12-14 制定并生效。适用对象：本项目全部成员，含主理人、编程、数据分析、架构、分析综合、验收/评审。）

## 1. 一句话

**一张卡 = 一个本地分支 = 一个独立 worktree。** 从最新 `develop` 切出，在自己的 worktree 里改、测、提交；验收通过后，由主理人**一个人**合回 `develop`。

## 2. 分支怎么起名

沿用 AGENTS.md §3 的 git flow：

| 分支 | 用途 | 从哪来 | 合到哪 | 推远程？ |
| --- | --- | --- | --- | --- |
| `main` | 生产 | — | — | 是 |
| `develop` | 集成（日常基线） | — | — | 是 |
| `feature/<slug>` | 功能、文档、测试数据 | `develop` | `develop` | **否，只在本地** |
| `bugfix/<slug>` | 缺陷修复 | `develop` | `develop` | **否，只在本地** |
| `release/<version>` / `hotfix/<name>` | 发布 / 紧急修复 | `develop` / `main` | `main` 并回 `develop` | 按发布流程 |

- `<slug>` 用小写短横线，建议带卡号或短名：`feature/w3-stability`、`bugfix/w3-b15-order`。
- 一张卡只用一个分支；不许多张卡共用一个 worktree。

## 3. 开工前（卡的 owner）

1. 先 `team claim` 成功，读 `resultDefinition` / `writeScopes` / 卡上的 thread。
2. 在**主工作树**（`riskmodels/`，develop）里开 worktree（只建目录和分支，不改文件）：

   ```bash
   cd /Users/siyuan/Documents/projects/riskmodels
   git worktree add ../riskmodels-wt/<分支名> -b <分支名> develop
   cd ../riskmodels-wt/<分支名>
   ```

3. 新 worktree 里**没有**被 .gitignore 忽略的东西，第一次进去先补：
   - 测试数据软链：把主目录 `test/creditcard.csv.gz`、`test/germancredit.csv.gz` 的软链照原样建一份（指向 `data/` 下的源文件）；
   - 要看的本地资料：`docs/plans/`、`docs/references/`、`docs/spikes/` 等，可从主目录软链或复制；
   - 统一解释器：`~/.venvs/jep/bin/python`。
4. **确认 import 路径**：pytest 由 `pyproject.toml` 的 `pythonpath = ["src"]` 优先导入本 worktree 的 src。开工前自检一次，打印 `syriskmodels.__file__` 并确认是 `<当前 worktree>/src/syriskmodels/__init__.py`（不是 `/Users/siyuan/Documents/projects/riskmodels/src/syriskmodels/__init__.py`）：

   ```bash
   PYTHONPATH=src ~/.venvs/jep/bin/python -c "import syriskmodels; print(syriskmodels.__file__)"
   # 或在 pytest 里临时加一条打印该值的用例（pytest -q -s 跑完即删，不提交）
   ```

   普通 `python -c "import syriskmodels"` 不经过 pytest 的 pythonpath，仍会走主树的 editable `.pth`（绝对路径），不能拿它当自检。
   **禁止在 worktree 里 `pip install -e .`**：`~/.venvs/jep` 是共享 venv，它的 `__editable__.syriskmodels-*.pth` 全局只有一行，会把所有 worktree 一起改指到最后一个 install。
5. **只改本卡 writeScopes 里的文件**。writeScopes 是写权限边界，不会因为用了 worktree 而放宽。
6. 一次拿不到（claim 失败、写范围冲突）就停下报告，不要硬干。

## 4. 改、测、提交

- 在自己的分支上小步提交，提交信息照 AGENTS.md 用 Conventional Commits：`fix(scorecard): …`、`feat(models): …`、`docs(workflow): …`。
- 提交前跑相关测试；收尾跑全量 `~/.venvs/jep/bin/python -m pytest test/ -q`。
- 完成后 `team submit`，报告写：**分支名、HEAD sha、`git diff --stat`、测试命令与退出码**。
- **禁止** `git push` feature/bugfix 分支；**禁止**把自己 worktree 之外（别人卡、主目录）的改动一起 commit；**禁止**直接改 `develop` 工作树里的业务文件。

## 5. 验收（QA）

- QA 复核时看该卡的 worktree / 分支：`git diff develop...<分支名>` 就是这张卡的全部改动。
- accept 之前不改代码、不合并。QA 结论写进卡的 thread。
- 验收不通过：在 thread 里写清要改什么；owner 在自己的 worktree 里改完再 submit。

## 6. 合并（只有主理人一个人做）

按依赖顺序**逐张**处理，不批量合：

1. `git switch develop`（在主工作树）→ 若远端有更新先 `git pull --ff-only`。
2. `git merge --no-ff <分支名>`。
3. 在 `develop` 上跑全量测试 `~/.venvs/jep/bin/python -m pytest test/ -q`，全绿才算合入。
4. 清理：`git worktree remove ../riskmodels-wt/<分支名>`，再 `git branch -d <分支名>`。
5. 全绿后才可 `git push origin develop`。

**有冲突就停手**：不要代为改代码；退回该卡 owner，让他在自己的 worktree 里 `git rebase develop` 解决（只在原 writeScopes 内），改完重新验证。

其他成员不得自行 merge 到 `develop`、不得 push。

## 7. 存量迁移（W3 第一批，一次性）

现在 `develop` 的主工作树里还堆着 W3 第一批改动（已验收但未提交，#13/#17/#18 在途）。恢复开发前先做一次：

- 按各卡的 writeScopes 把未提交改动分到该卡的 `feature/<slug>` 分支并提交（能一一对应的文件直接归卡；同一文件先后被两张卡改过的，写清归属）；
- 让 `develop` 回到干净基线，此后按本规范只通过合并进入 `develop`。

迁移完成前不启新卡。

## 8. 谁负责什么

| 角色 | 职责 |
| --- | --- |
| 卡 owner（成员） | 在 worktree + 自己的分支里改、测、提交；`team submit` 写清分支名和 HEAD；不改写别人分支 |
| QA（验收/评审） | 独立复核，写结论；不修代码、不合并 |
| 主理人（墨渊） | 派卡与 writeScopes / blockedBy；建 worktree 指引；**唯一合并人**：merge --no-ff、合并后跑全量测试、清理 worktree 与分支 |
| Human | 定目标与验收门；不参与日常合并 |

## 9. 开工前自查（贴在每张卡理解里）

- [ ] claim 成功，读完了 resultDefinition / thread
- [ ] 分支名合法（feature/ 或 bugfix/ 前缀），从最新 develop 切出
- [ ] 在 `../riskmodels-wt/<分支名>` 里干活，不是在主工作树
- [ ] 测试数据软链与本地资料已补
- [ ] 确认 pytest 导入的是本 worktree 的 src（打印 `syriskmodels.__file__`）；没有在 worktree 里 `pip install -e .`
- [ ] 只改 writeScopes 内的文件
- [ ] 已在自己分支上 commit，没有改主工作树、没有 push
- [ ] submit 里写了分支名 + HEAD sha + diff stat + 测试命令/退出码
