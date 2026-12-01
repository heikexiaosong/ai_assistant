from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class FourTableState:
    """四表联合状态快照：企业账、银行账、对账记录、余额调节表。"""

    ent_status: str              # 企业账状态: '1'未对账 '2'对账中 '3'已勾兑 '4'已对账 '5'未达账
    bank_status: str             # 银行账状态: '1'未对账 '2'对账中 '3'已勾兑 '4'已对账 '5'未达账
    blend_type: str              # 勾兑类型: 'NONE' | '1'(未勾兑) | '2'(自动勾兑) | '3'(手动勾兑)
    has_batch_no: bool           # 是否存在勾兑批次号/单号
    recon_record_status: str     # 对账记录状态: 'NONE' | 'ACTIVE' | 'VOIDED'
    adj_sheet_status: str        # 余额调节表状态: 'OPEN' | 'CARRIED_OVER' | 'REVERSED'
    his_unreconciled_flag: str   # 历史明细未达账标记: '1' | '5'

    def key(self) -> str:
        return (
            f"ent={self.ent_status}|bank={self.bank_status}|bt={self.blend_type}|"
            f"batch={'Y' if self.has_batch_no else 'N'}|rec={self.recon_record_status}|"
            f"adj={self.adj_sheet_status}|his={self.his_unreconciled_flag}"
        )


@dataclass(frozen=True)
class Invariant:
    code: str
    description: str
    predicate: Callable[[FourTableState], bool]


@dataclass(frozen=True)
class TransitionRule:
    event: str
    guard: Callable[[FourTableState], bool]
    apply: Callable[[FourTableState], FourTableState]


DEFAULT_INVARIANTS: List[Invariant] = [
    Invariant(
        code="INV-4T-1",
        description="已勾兑(3)或已对账(4)时，必须存在生效对账记录与批次号，且勾兑类型不能为 1(未勾兑)",
        predicate=lambda s: (
            True
            if ("3" not in (s.ent_status, s.bank_status) and "4" not in (s.ent_status, s.bank_status))
            else (s.recon_record_status == "ACTIVE" and s.has_batch_no and s.blend_type != "1")
        ),
    ),
    Invariant(
        code="INV-4T-2",
        description="余额调节表处于已结转(CARRIED_OVER)时，不应仍停留在初始双未对账(1)且无任何勾兑记录",
        predicate=lambda s: (
            True
            if s.adj_sheet_status != "CARRIED_OVER"
            else not (s.ent_status == "1" and s.bank_status == "1" and s.recon_record_status == "NONE")
        ),
    ),
    Invariant(
        code="INV-4T-3",
        description="反结转(REVERSED)后，批次号应已清空、对账记录不应仍为 ACTIVE，且历史未达账标记不应残留 5",
        predicate=lambda s: (
            True
            if s.adj_sheet_status != "REVERSED"
            else (
                not s.has_batch_no
                and s.recon_record_status != "ACTIVE"
                and s.his_unreconciled_flag == "1"
            )
        ),
    ),
]


def build_default_rules() -> List[TransitionRule]:
    def auto_to_reconciling(s: FourTableState) -> FourTableState:
        return replace(
            s,
            ent_status="2" if s.ent_status == "1" else s.ent_status,
            bank_status="2" if s.bank_status == "1" else s.bank_status,
        )

    def match_blend(s: FourTableState) -> FourTableState:
        next_bt = s.blend_type if s.blend_type in ("2", "3") else "2"
        return replace(
            s,
            ent_status="3",
            bank_status="3",
            blend_type=next_bt,
            has_batch_no=True,
            recon_record_status="ACTIVE",
            adj_sheet_status="OPEN",
        )

    def carryover_review(s: FourTableState) -> FourTableState:
        is_unblended = s.blend_type == "1"
        target = "5" if is_unblended else "4"
        return replace(
            s,
            ent_status=target,
            bank_status=target,
            adj_sheet_status="CARRIED_OVER",
            his_unreconciled_flag="5" if target == "5" else s.his_unreconciled_flag,
        )

    def reverse_carryover(s: FourTableState) -> FourTableState:
        back_to_5 = s.ent_status == "5" and s.bank_status == "5"
        target = "5" if back_to_5 else "1"
        return replace(
            s,
            ent_status=target,
            bank_status=target,
            blend_type="NONE" if target == "1" else s.blend_type,
            has_batch_no=False,
            recon_record_status="VOIDED",
            adj_sheet_status="REVERSED",
            his_unreconciled_flag="1",
        )

    return [
        TransitionRule(
            event="AUTO_TO_RECONCILING",
            guard=lambda s: s.adj_sheet_status != "CARRIED_OVER" and ("1" in (s.ent_status, s.bank_status)),
            apply=auto_to_reconciling,
        ),
        TransitionRule(
            event="MATCH_BLEND",
            guard=lambda s: s.adj_sheet_status != "CARRIED_OVER"
            and ("2" in (s.ent_status, s.bank_status) or "1" in (s.ent_status, s.bank_status)),
            apply=match_blend,
        ),
        TransitionRule(
            event="CARRYOVER_REVIEW",
            guard=lambda s: (
                s.adj_sheet_status != "CARRIED_OVER"
                and s.ent_status != "1"
                and s.bank_status != "1"
                and (s.blend_type == "1" or (s.recon_record_status == "ACTIVE" and s.has_batch_no))
            ),
            apply=carryover_review,
        ),
        TransitionRule(
            event="REVERSE_CARRYOVER",
            guard=lambda s: s.adj_sheet_status == "CARRIED_OVER",
            apply=reverse_carryover,
        ),
    ]


class FourTableStateMachineExplorer:
    """支持单步推进、BFS 全量可达空间推演与 DFS 环路/死胡同分析的状态机验证器。"""

    def __init__(
        self,
        rules: List[TransitionRule],
        invariants: List[Invariant],
        events: Optional[List[str]] = None,
    ):
        self.rules = rules
        self.invariants = invariants
        self.events = events or sorted({r.event for r in rules})

    def check_invariants(self, state: FourTableState) -> List[str]:
        return [
            f"{inv.code}: {inv.description}"
            for inv in self.invariants
            if not inv.predicate(state)
        ]

    def step(self, state: FourTableState, event: str) -> List[FourTableState]:
        return [
            rule.apply(state)
            for rule in self.rules
            if rule.event == event and rule.guard(state)
        ]

    def bfs(self, initial: FourTableState) -> Dict:
        start_key = initial.key()
        visited: Dict[str, FourTableState] = {start_key: initial}
        shortest_paths: Dict[str, List[str]] = {start_key: []}
        edges: List[Tuple[str, str, str]] = []
        violations: List[Dict] = []

        init_v = self.check_invariants(initial)
        if init_v:
            violations.append({"state": start_key, "path": [], "failed": init_v})

        queue = deque([initial])
        while queue:
            curr = queue.popleft()
            ck = curr.key()
            cpath = shortest_paths[ck]

            for ev in self.events:
                for nxt in self.step(curr, ev):
                    nk = nxt.key()
                    step_desc = f"{ev} -> {nk}"
                    edges.append((ck, ev, nk))

                    v = self.check_invariants(nxt)
                    if v:
                        violations.append({"state": nk, "path": cpath + [step_desc], "failed": v})

                    if nk not in visited:
                        visited[nk] = nxt
                        shortest_paths[nk] = cpath + [step_desc]
                        queue.append(nxt)

        return {
            "reachable_count": len(visited),
            "reachable_states": list(visited.keys()),
            "shortest_paths": shortest_paths,
            "edges": edges,
            "violations": violations,
        }

    def dfs(self, initial: FourTableState, max_depth: int = 8) -> Dict:
        on_stack = set()
        cycles: List[Dict] = []
        dead_ends: List[Dict] = []
        all_paths: List[List[str]] = []

        def _dfs(curr: FourTableState, depth: int, path: List[str]):
            k = curr.key()
            if depth >= max_depth:
                all_paths.append(path + [f"[MAX_DEPTH:{max_depth}]"])
                return

            on_stack.add(k)
            moved = False

            for ev in self.events:
                for nxt in self.step(curr, ev):
                    moved = True
                    nk = nxt.key()
                    step_desc = f"{ev} -> {nk}"
                    if nk in on_stack:
                        cycles.append({"back_to": nk, "path": path + [step_desc]})
                    else:
                        _dfs(nxt, depth + 1, path + [step_desc])

            on_stack.remove(k)
            if not moved:
                dead_ends.append({"state": k, "path": path})
                all_paths.append(path)

        _dfs(initial, 0, [])
        return {
            "cycles": cycles,
            "dead_ends": dead_ends,
            "all_paths": all_paths,
        }


if __name__ == "__main__":
    explorer = FourTableStateMachineExplorer(
        rules=build_default_rules(),
        invariants=DEFAULT_INVARIANTS,
        events=["AUTO_TO_RECONCILING", "MATCH_BLEND", "CARRYOVER_REVIEW", "REVERSE_CARRYOVER"],
    )

    init_state = FourTableState(
        ent_status="1",
        bank_status="1",
        blend_type="NONE",
        has_batch_no=False,
        recon_record_status="NONE",
        adj_sheet_status="OPEN",
        his_unreconciled_flag="5",
    )

    bfs_res = explorer.bfs(init_state)
    dfs_res = explorer.dfs(init_state, max_depth=8)

    print(f"可达状态总数: {bfs_res['reachable_count']}")
    print(f"不变量违规记录数: {len(bfs_res['violations'])}")
    print(f"无出边死胡同数: {len(dfs_res['dead_ends'])}")
    print(f"DFS 环路回边数: {len(dfs_res['cycles'])}")
    for i, st in enumerate(bfs_res["reachable_states"], 1):
        print(f"S{i}: {st}")
