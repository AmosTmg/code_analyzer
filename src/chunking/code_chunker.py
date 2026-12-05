"""Step 3 - structural chunking of programming languages (functions, classes, methods...).

Strategy
  * Top-level function/class/definition  -> one chunk if it fits `max_chunk_tokens`.
  * Oversized class                       -> header chunk + one chunk per method (parent context kept).
  * Oversized function                    -> split between statements of its body (part 1/N ...).
  * A single statement still too big      -> token-based line split (last resort).
  * Everything else (imports, constants)  -> grouped as 'imports' / 'module_code' gap chunks.
Nested functions/classes inside a function stay inside that function's chunk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .common import (LineIndex, RawChunk, emit_split, gap_chunks, node_end_line, node_start_line,
                     node_text, split_range)
from .config import ChunkConfig


@dataclass
class LangConfig:
    classes: set
    functions: set
    definitions: set = field(default_factory=set)
    wrappers: Dict[str, Tuple[str, ...]] = field(default_factory=dict)   # node type -> fields holding the real node
    comments: set = field(default_factory=lambda: {"comment"})
    var_functions: bool = False       # JS/TS: const fn = () => {}


_JS_FUNCS = {"function_declaration", "generator_function_declaration", "method_definition",
             "function_expression", "arrow_function", "generator_function"}

LANGUAGES: Dict[str, LangConfig] = {
    "python": LangConfig({"class_definition"}, {"function_definition"},
                         wrappers={"decorated_definition": ("definition",)}),
    "java": LangConfig({"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"},
                       {"method_declaration", "constructor_declaration"},
                       comments={"line_comment", "block_comment"}),
    "javascript": LangConfig({"class_declaration"}, set(_JS_FUNCS),
                             wrappers={"export_statement": ("declaration", "value")}, var_functions=True),
    "typescript": LangConfig({"class_declaration", "abstract_class_declaration"}, set(_JS_FUNCS),
                             {"interface_declaration", "type_alias_declaration", "enum_declaration"},
                             wrappers={"export_statement": ("declaration", "value")}, var_functions=True),
    "c": LangConfig(set(), {"function_definition"},
                    {"struct_specifier", "enum_specifier", "type_definition"}),
    "cpp": LangConfig({"class_specifier", "struct_specifier", "namespace_definition"}, {"function_definition"},
                      {"enum_specifier", "type_definition"},
                      wrappers={"template_declaration": ()}),
    "go": LangConfig(set(), {"function_declaration", "method_declaration"}, {"type_declaration"}),
    "rust": LangConfig({"impl_item", "trait_item", "mod_item"}, {"function_item"},
                       {"struct_item", "enum_item", "type_item", "const_item"},
                       comments={"line_comment", "block_comment"}),
}
LANGUAGES["jsx"] = LANGUAGES["javascript"]
LANGUAGES["tsx"] = LANGUAGES["typescript"]

BLOCK_TYPES = {"block", "statement_block", "compound_statement", "constructor_body"}
IDENT_TYPES = {"identifier", "field_identifier", "qualified_identifier", "destructor_name", "operator_name",
               "type_identifier"}
TYPE_LABELS = {"interface_declaration": "interface", "enum_declaration": "enum", "record_declaration": "record",
               "struct_specifier": "struct", "impl_item": "impl", "trait_item": "trait",
               "mod_item": "module", "namespace_definition": "namespace", "class_specifier": "class"}
DEF_LABELS = {"struct_item": "struct", "enum_item": "enum", "type_item": "type", "const_item": "constant",
              "type_declaration": "type", "type_alias_declaration": "type", "interface_declaration": "interface",
              "enum_declaration": "enum", "struct_specifier": "struct", "enum_specifier": "enum",
              "type_definition": "type"}


class _Walker:
    def __init__(self, lines: List[str], language: str, cfg: ChunkConfig):
        self.lc = LANGUAGES[language]
        self.cfg = cfg
        self.max = cfg.max_chunk_tokens
        self.idx = LineIndex(lines, cfg.chars_per_token)
        self.lines = lines
        self.known = self.lc.classes | self.lc.functions | self.lc.definitions

    # ------------------------------------------------------------ node helpers
    def _unwrap(self, node):
        for _ in range(3):
            if node.type not in self.lc.wrappers:
                break
            fields = self.lc.wrappers[node.type]
            child = None
            if fields:
                for f in fields:
                    child = node.child_by_field_name(f)
                    if child is not None:
                        break
            else:
                child = next((c for c in node.named_children if c.type in self.known), None)
            if child is None:
                break
            node = child
        return node

    def _function_node(self, inner):
        """For `const f = () => {}` return the arrow/function node; otherwise the node itself."""
        if inner.type in ("lexical_declaration", "variable_declaration"):
            for decl in inner.named_children:
                if decl.type == "variable_declarator":
                    value = decl.child_by_field_name("value")
                    if value is not None and value.type in self.lc.functions:
                        return value
        return inner

    def _kind(self, inner) -> Optional[str]:
        t = inner.type
        if t in self.lc.classes:
            return "class"
        if t in self.lc.functions:
            return "function"
        if t in self.lc.definitions:
            return "definition"
        if self.lc.var_functions and t in ("lexical_declaration", "variable_declaration"):
            if self._function_node(inner) is not inner:
                return "function"
        return None

    def _name(self, node) -> Optional[str]:
        n = node.child_by_field_name("name")
        if n is not None:
            return node_text(n)
        if node.type == "impl_item":
            return node_text(node.child_by_field_name("type")) or None
        if node.type in ("function_definition", "type_definition"):         # C / C++
            d = node.child_by_field_name("declarator")
            while d is not None and d.type not in IDENT_TYPES:
                nxt = d.child_by_field_name("declarator")
                if nxt is None:
                    break
                d = nxt
            return node_text(d) or None
        if node.type in ("lexical_declaration", "variable_declaration"):
            for decl in node.named_children:
                if decl.type == "variable_declarator":
                    return node_text(decl.child_by_field_name("name")) or None
        if node.type == "type_declaration":                                   # Go
            for c in node.named_children:
                if c.type == "type_spec":
                    return node_text(c.child_by_field_name("name")) or None
        if node.type == "namespace_definition":
            return "<anonymous>"
        return None

    def _receiver_class(self, inner) -> Optional[str]:                       # Go methods
        if inner.type == "method_declaration":
            m = re.findall(r"(\w+)\s*\)", node_text(inner.child_by_field_name("receiver")))
            return m[-1] if m else None
        return None

    def _start_with_comments(self, node) -> int:
        start = node_start_line(node)
        prev = node.prev_sibling
        while prev is not None and prev.type in self.lc.comments and node_end_line(prev) >= start - 1:
            start = node_start_line(prev)
            prev = prev.prev_sibling
        return start

    def _members(self, inner) -> list:
        body = inner.child_by_field_name("body")
        if body is None:
            return []
        members = []
        for c in body.named_children:
            if c.type in ("enum_body_declarations",):
                members.extend(c.named_children)
            else:
                members.append(c)
        return members

    # ------------------------------------------------------------ main walk
    def run(self, root, total_lines: int) -> List[RawChunk]:
        out: List[RawChunk] = []
        self._visit(list(root.named_children), out, None, None)
        out += gap_chunks(self.idx, out, 1, total_lines, self.max)
        return sorted(out, key=lambda c: (c.start_line, c.end_line))

    def _visit(self, nodes, out: List[RawChunk], class_name: Optional[str], parent: Optional[str]):
        for node in nodes:
            if node.type in self.lc.comments:
                continue
            inner = self._unwrap(node)
            kind = self._kind(inner)
            if kind is None:
                continue
            start, end = self._start_with_comments(node), node_end_line(node)
            name = self._name(inner)
            sig = self.lines[node_start_line(inner) - 1].strip()[:200]
            if kind == "class":
                self._emit_class(inner, start, end, name, sig, out, class_name, parent)
            elif kind == "function":
                self._emit_function(inner, start, end, name, sig, out, class_name, parent)
            else:
                out += emit_split(self.idx, start, end, self.max, chunk_type=DEF_LABELS.get(inner.type, "definition"),
                                  symbol_name=name, class_name=class_name, parent_symbol=parent, signature=sig)

    def _emit_class(self, inner, start, end, name, sig, out, outer_class, outer_parent):
        label = TYPE_LABELS.get(inner.type, "class")
        parent = outer_parent
        if self.idx.tokens(start, end) <= self.max:
            out.append(RawChunk(start, end, label, name, class_name=outer_class, parent_symbol=parent, signature=sig))
            return
        local: List[RawChunk] = []
        self._visit(self._members(inner), local, name, name)
        if not local:                                  # nothing to split on -> plain token split
            out += emit_split(self.idx, start, end, self.max, chunk_type=label, symbol_name=name,
                              class_name=outer_class, parent_symbol=parent, signature=sig)
            return
        first = min(c.start_line for c in local)
        if first > start and not self.idx.is_blank(start, first - 1):
            local += emit_split(self.idx, start, first - 1, self.max, chunk_type=f"{label}_header",
                                symbol_name=name, class_name=name, parent_symbol=parent, signature=sig)
        local += gap_chunks(self.idx, local, start, end, self.max, chunk_type=f"{label}_members",
                            class_name=name, parent_symbol=parent, label_imports=False)
        out += local

    def _emit_function(self, inner, start, end, name, sig, out, class_name, parent):
        label = "method" if class_name else "function"
        class_name = class_name or self._receiver_class(inner)
        if class_name and label == "function":
            label = "method"
        common = dict(chunk_type=label, symbol_name=name, class_name=class_name,
                      parent_symbol=parent or class_name, signature=sig)
        if self.idx.tokens(start, end) <= self.max:
            out.append(RawChunk(start, end, **common))
            return
        fn = self._function_node(inner)
        body = fn.child_by_field_name("body")
        stmts = list(body.named_children) if body is not None and body.type in BLOCK_TYPES else []
        ranges: List[Tuple[int, int]] = []
        group_start, last_end = start, None
        for s in stmts:
            s_end = node_end_line(s)
            if (last_end is not None and last_end >= group_start
                    and self.idx.tokens(group_start, s_end) > self.max):
                ranges.append((group_start, last_end))        # close the group at a statement boundary
                group_start = last_end + 1
            last_end = s_end
        ranges.append((group_start, end))
        final: List[Tuple[int, int]] = []
        for a, b in ranges:                                   # statement still too big -> token split
            final.extend(split_range(self.idx, a, b, self.max))
        total = len(final)
        for i, (a, b) in enumerate(final):
            out.append(RawChunk(a, b, part_number=i + 1, total_parts=total, is_partial=total > 1, **common))


def chunk_code(tree, lines: List[str], language: str, cfg: ChunkConfig) -> List[RawChunk]:
    if language not in LANGUAGES:
        return []
    return _Walker(lines, language, cfg).run(tree.root_node, len(lines))
