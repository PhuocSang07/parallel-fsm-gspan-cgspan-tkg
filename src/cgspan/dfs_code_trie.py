"""DFS-code trie for cgSpan early termination.

Each node in the trie represents a DFS code prefix. When a prefix is marked
as an ET-failure, the subtree rooted there can be pruned during search.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.dfs.dfs_edge import DFSEdge


class _TrieNode:
    def __init__(self) -> None:
        self.children: Dict[DFSEdge, _TrieNode] = {}
        self.et_failure: bool = False  # this prefix leads to no new closed patterns


class DFSCodeTrie:
    def __init__(self) -> None:
        self._root = _TrieNode()

    def _get_node(self, prefix: List[DFSEdge]) -> Optional[_TrieNode]:
        node = self._root
        for edge in prefix:
            node = node.children.get(edge)
            if node is None:
                return None
        return node

    def _ensure_node(self, prefix: List[DFSEdge]) -> _TrieNode:
        node = self._root
        for edge in prefix:
            if edge not in node.children:
                node.children[edge] = _TrieNode()
            node = node.children[edge]
        return node

    def mark_et_failure(self, prefix: List[DFSEdge]) -> None:
        self._ensure_node(prefix).et_failure = True

    def is_et_failure(self, prefix: List[DFSEdge]) -> bool:
        node = self._get_node(prefix)
        return node is not None and node.et_failure
