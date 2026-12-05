"""HTML chunking: one chunk per meaningful element (header, main, section, form, script, style...).

Oversized elements are descended into so tags are never cut in half; leftover lines of the
parent (its opening tag, text) become an 'html_fragment' chunk with the parent as context.
Tiny sibling elements are merged. id/class names are stored so retrieval can link HTML to CSS/JS.
"""
from __future__ import annotations

from typing import List, Optional

from .common import (LineIndex, RawChunk, emit_split, gap_chunks, merge_tiny, node_end_line,
                     node_start_line, node_text)
from .config import ChunkConfig

ELEMENTS = {"element", "script_element", "style_element"}
TRANSPARENT = {"html", "body"}          # descend into these instead of chunking them


def _tag_info(el):
    tag, el_id, classes = None, None, []
    start_tag = next((c for c in el.children if c.type in ("start_tag", "self_closing_tag")), None)
    if start_tag is not None:
        for c in start_tag.children:
            if c.type == "tag_name":
                tag = node_text(c).lower()
            elif c.type == "attribute":
                name_node = next((x for x in c.children if x.type == "attribute_name"), None)
                val_node = next((x for x in c.children
                                 if x.type in ("quoted_attribute_value", "attribute_value")), None)
                name = node_text(name_node).lower()
                value = node_text(val_node).strip("\"'")
                if name == "id":
                    el_id = value
                elif name == "class":
                    classes = value.split()
    return tag or "element", el_id, classes


def chunk_html(tree, lines: List[str], cfg: ChunkConfig) -> List[RawChunk]:
    idx = LineIndex(lines, cfg.chars_per_token)
    max_tokens = cfg.max_chunk_tokens

    def visit(nodes, out: List[RawChunk], parent: Optional[str]):
        for n in nodes:
            if n.type not in ELEMENTS:
                continue
            tag, el_id, classes = _tag_info(n)
            kids = [c for c in n.named_children if c.type in ELEMENTS]
            if tag in TRANSPARENT:
                visit(kids, out, parent)
                continue
            s, e = node_start_line(n), node_end_line(n)
            symbol = tag + (f"#{el_id}" if el_id else "")
            ctype = {"script": "html_script", "style": "html_style"}.get(tag, "html_element")
            extra = {"tag": tag, "element_id": el_id, "css_classes": " ".join(classes) or None}
            if idx.tokens(s, e) <= max_tokens or not kids:
                out.extend(emit_split(idx, s, e, max_tokens, chunk_type=ctype, symbol_name=symbol,
                                      parent_symbol=parent, extra=extra))
                continue
            local: List[RawChunk] = []
            visit(kids, local, symbol)
            local += gap_chunks(idx, local, s, e, max_tokens, chunk_type="html_fragment",
                                parent_symbol=symbol, label_imports=False)
            out.extend(local)

    out: List[RawChunk] = []
    visit(list(tree.root_node.named_children), out, None)
    out += gap_chunks(idx, out, 1, len(lines), max_tokens, chunk_type="html_fragment", label_imports=False)
    out = merge_tiny(idx, out, cfg.min_chunk_tokens, max_tokens, ("html_element",), "html_group")
    return sorted(out, key=lambda c: (c.start_line, c.end_line))
