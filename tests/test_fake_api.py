"""The fake Binary Ninja API behaves like the parts of the real one it models."""

from __future__ import annotations

import json

import pytest

import binaryninja as bn
from binaryninja import mediumlevelil as il


def test_enum_values_match_the_real_api():
    assert bn.SymbolType.FunctionSymbol == 0 and bn.SymbolType.ImportAddressSymbol == 1
    assert bn.SymbolType.ImportedFunctionSymbol == 2 and bn.SymbolType.ExternalSymbol == 5
    assert bn.HighlightStandardColor.NoHighlightColor == 0 and bn.HighlightStandardColor.RedHighlightColor == 4
    assert bn.HighlightStandardColor.BlackHighlightColor == 9
    assert bn.HighlightColorStyle.CustomHighlightColor == 2
    assert bn.MessageBoxIcon.ErrorIcon == 3 and bn.MessageBoxButtonResult.CancelButton == 3
    assert bn.SegmentFlag.SegmentReadable == 4 and bn.SectionSemantics.ReadWriteDataSectionSemantics == 3
    assert bn.MediumLevelILOperation["MLIL_CALL_SSA"].name == "MLIL_CALL_SSA"


def test_view_bytes_segments_sections():
    view = bn.BinaryView(b"\x01\x02\x03\x04", start=0x1000, segments=[bn.Segment(0x1000, 4, 5)], sections=[bn.Section(".text", 0x1000, 2)])
    assert view.read(0x1001, 2) == b"\x02\x03" and view.read(0x1003, 10) == b"\x04" and view.read(0x2000, 1) == b""
    assert view.write(0x1002, b"\xff\xff\xff") == 2 and view.read(0x1000, 4) == b"\x01\x02\xff\xff"
    assert view.write(0x5000, b"\x00") == 0
    with pytest.raises(ValueError):
        view.read(-1, 1)
    with pytest.raises(TypeError):
        view.write(0x1000, "text")  # type: ignore[arg-type]
    segment = view.get_segment_at(0x1002)
    assert segment.readable and segment.executable and not segment.writable and 0x1003 in segment
    assert view.get_segment_at(0x2000) is None
    assert [s.name for s in view.get_sections_at(0x1001)] == [".text"] and view.get_sections_at(0x1003) == []
    assert view.start == 0x1000 and view.end == 0x1004 and view.length == 4 and list(view.sections) == [".text"]


def test_functions_symbols_comments_and_metadata():
    view = bn.BinaryView()
    func = view.add_function(0x10, "main", size=0x10)
    assert view.functions == [func] and view.get_function_at(0x10) is func
    assert view.get_functions_containing(0x1F) == [func] and view.get_functions_containing(0x20) == []
    assert view.get_symbol_at(0x10).name == "main" and "main" in view.symbols
    view.define_user_symbol(bn.Symbol("DataSymbol", 0x100, "g_value"))
    assert view.get_symbol_at(0x100).type == bn.SymbolType.DataSymbol
    view.set_comment_at(0x10, "c")
    assert view.get_comment_at(0x10) == "c" and view.address_comments == {0x10: "c"}
    view.set_comment_at(0x10, "")
    assert view.get_comment_at(0x10) == ""
    with pytest.raises(TypeError):
        view.set_comment_at(0x10, 5)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        view.query_metadata("missing")
    view.store_metadata("k", "v")
    assert view.query_metadata("k") == "v"
    with pytest.raises(TypeError):
        view.store_metadata("k", object())
    view.remove_metadata("k")
    view.remove_metadata("k")
    assert func.lowest_address == 0x10 and func.highest_address == 0x1F and repr(func) == "<func: main@0x10>"
    view.remove_function(func)
    assert view.functions == []


def test_undo_transactions():
    view = bn.BinaryView()
    func = view.add_function(0x10, "f")
    with view.undoable_transaction():
        func.set_comment_at(0x10, "a")
        func.set_user_instr_highlight(0x10, bn.HighlightStandardColor.RedHighlightColor)
    assert view.undo() and func.comments == {} and func.highlights == {}
    assert not view.undo()
    with pytest.raises(RuntimeError):
        with view.undoable_transaction():
            func.set_comment_at(0x10, "b")
            raise RuntimeError("abort")
    assert func.comments == {} and view.file.events[-1][0] == "revert"
    with pytest.raises(RuntimeError):
        with view.undoable_transaction():
            with view.undoable_transaction():
                pass


def test_highlight_color_constructor_rules():
    assert bn.HighlightColor().style == bn.HighlightColorStyle.StandardHighlightColor
    mixed = bn.HighlightColor(color=bn.HighlightStandardColor.BlueHighlightColor, mix_color=bn.HighlightStandardColor.RedHighlightColor, mix=10)
    assert mixed.style == bn.HighlightColorStyle.MixedHighlightColor and mixed.mix == 10
    custom = bn.HighlightColor(red=1, green=2, blue=3, alpha=4)
    assert custom.style == bn.HighlightColorStyle.CustomHighlightColor and (custom.red, custom.alpha) == (1, 4)
    assert custom == bn.HighlightColor(red=1, green=2, blue=3, alpha=4) and hash(custom) == hash(bn.HighlightColor(red=1, green=2, blue=3, alpha=4))
    assert "CustomHighlightColor" in repr(custom)
    with pytest.raises(ValueError):
        bn.HighlightColor(red=256, green=0, blue=0)
    func = bn.BinaryView().add_function(0, "f")
    with pytest.raises(TypeError):
        func.set_user_instr_highlight(0, "red")


def test_settings_validate_schemas():
    settings = bn.Settings()
    assert not settings.register_setting("g.x", json.dumps({"title": "t", "type": "boolean", "description": "d"}))
    assert settings.register_group("g", "Group") and not settings.register_group("", "x")
    good = {"title": "t", "type": "number", "description": "d", "default": 2, "minValue": 1, "maxValue": 3}
    assert settings.register_setting("g.n", json.dumps(good))
    assert not settings.register_setting("g.n", json.dumps(good))
    for bad in (
        {"title": "t", "type": "number", "description": "d", "default": 5, "minValue": 1, "maxValue": 3},
        {"title": "t", "type": "number", "description": "d", "minValue": 3, "maxValue": 1},
        {"title": "t", "type": "number", "description": "d", "default": True},
        {"title": "t", "type": "boolean", "description": "d", "default": 1},
        {"title": "t", "type": "string", "description": "d", "default": 1},
        {"title": "t", "type": "string", "description": "d", "default": "c", "enum": ["a", "b"]},
        {"title": "t", "type": "string", "description": "d", "default": "a", "enum": ["a"], "enumDescriptions": []},
        {"title": "t", "type": "colour", "description": "d"},
        {"title": "", "type": "string", "description": "d"},
    ):
        assert not settings.register_setting("g.bad", json.dumps(bad)), bad
    assert not settings.register_setting("g.bad", "{not json")
    assert not settings.register_setting("g.bad", "[1]")
    assert not settings.register_setting("nodot", json.dumps(good))
    assert settings.get_integer("g.n") == 2 and settings.contains("g.n")
    resource = object()
    assert settings.set_integer("g.n", 3, resource) and settings.get_integer("g.n", resource) == 3 and settings.get_integer("g.n") == 2
    assert not settings.set_bool("g.missing", True)
    assert settings.get_string("g.missing") == ""


def test_interaction_and_tasks():
    bn.queue_answers("get_text_line_input", "abc")
    assert bn.get_text_line_input("p", "t") == b"abc" and bn.get_text_line_input("p", "t") is None
    with pytest.raises(UnicodeEncodeError):
        bn.get_choice_input("p", "t", ["\u20ac\u4e00"])
    assert bn.show_message_box("t", "x", bn.MessageBoxButtonSet.YesNoButtonSet) == bn.MessageBoxButtonResult.NoButton
    bn.show_plain_text_report("t", "c")
    assert bn.reports[-1]["kind"] == "text"
    bn.execute_on_main_thread_and_wait(lambda: None)

    class Task(bn.BackgroundTaskThread):
        def run(self):
            self.progress = "working"

    task = Task("start", True)
    task.start()
    task.join()
    assert task.finished and task.progress == "working" and not task.cancelled
    task.cancelled = True
    assert task.cancelled
    other = Task()
    other.cancel()
    assert other.cancelled


def test_il_builders():
    x = il.Variable("x")
    call = il.call([il.ssa(x, 1)], il.const_ptr(0x10), [il.var_ssa(il.ssa(x, 0))], address=4)
    assert call.operation.name == "MLIL_CALL_SSA" and call.output == [il.ssa(x, 1)]
    assert [node.operation.name for node in call.traverse(lambda n: n)] == ["MLIL_CALL_SSA", "MLIL_CONST_PTR", "MLIL_VAR_SSA"]
    assert il.ssa(x, 1) != il.ssa(il.Variable("x"), 1) and len({il.ssa(x, 1), il.ssa(x, 1)}) == 1
    assert "MLIL_CALL_SSA @ 0x4" in repr(call) and repr(il.ssa(x, 1)) == "<ssa x#1>" and str(x) == "x"
    function = il.MediumLevelILFunction(None, [il.nop(0), il.nop(1)], is_ssa=True)
    assert len(function) == 2 and function[1].instr_index == 1 and function.ssa_form is function
    assert [len(block) for block in function] == [2]
    assert il.ParameterVariables([x]).vars == [x]
    assert repr(il.ILIntrinsic("__rdtsc")) == "<intrinsic __rdtsc>"
    assert il.if_(il.const(1), 1, 2).operation.name == "MLIL_IF"


def test_types_mirror_the_real_api():
    assert bn.TypeClass.PointerTypeClass == 6 and bn.TypeClass.FunctionTypeClass == 8 and bn.TypeClass.WideCharTypeClass == 12
    const_char = bn.Type.char(const=True)
    pointer = bn.Type.pointer(None, const_char)
    prototype = bn.Type.function(bn.Type.void(), [pointer, bn.FunctionParameter(bn.Type.int(4), "n")])
    assert pointer.type_class.name == "PointerTypeClass" and pointer.target is const_char and bool(const_char.const)
    assert prototype.type_class.name == "FunctionTypeClass" and [p.type for p in prototype.parameters][0] is pointer
    assert prototype.parameters[1].name == "n" and bn.Type.int(8, confidence=7).confidence == 7
    assert bn.Type.array(const_char, 4).element_type is const_char
    view = bn.BinaryView()
    view.data_vars[0x10] = bn.DataVariable(0x10, 8, pointer)
    assert view.get_data_var_at(0x10).type is pointer and not hasattr(bn.DataVariable(0x20, 1), "type")
    func = view.add_function(0x100, "f", type=prototype)
    assert func.type is prototype and not hasattr(view.add_function(0x200, "g"), "type")
    assert il.Variable("v", type=pointer).type is pointer and not hasattr(il.Variable("w"), "type")
