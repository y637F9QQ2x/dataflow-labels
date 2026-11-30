"""Enums of the fake Binary Ninja API.

``SymbolType``, ``HighlightStandardColor``, ``HighlightColorStyle``,
``SegmentFlag``, ``SectionSemantics``, the message-box enums, ``SettingsScope``
and ``LogLevel`` use the values of the real ``binaryninja.enums``.

``MediumLevelILOperation`` only provides the *names* the adapter relies on;
its values are not the real ones (they differ between Binary Ninja versions,
which is why the adapter never compares them).
"""

from __future__ import annotations

import enum


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class HighlightColorStyle(enum.IntEnum):
    StandardHighlightColor = 0
    MixedHighlightColor = 1
    CustomHighlightColor = 2


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class LogLevel(enum.IntEnum):
    DebugLog = 0
    InfoLog = 1
    WarningLog = 2
    ErrorLog = 3
    AlertLog = 4


MediumLevelILOperation = enum.IntEnum(
    "MediumLevelILOperation",
    [
        "MLIL_NOP",
        "MLIL_SET_VAR",
        "MLIL_SET_VAR_SSA",
        "MLIL_SET_VAR_SSA_FIELD",
        "MLIL_SET_VAR_SPLIT_SSA",
        "MLIL_SET_VAR_ALIASED",
        "MLIL_SET_VAR_ALIASED_FIELD",
        "MLIL_VAR_SSA",
        "MLIL_VAR_SSA_FIELD",
        "MLIL_VAR_ALIASED",
        "MLIL_VAR_ALIASED_FIELD",
        "MLIL_VAR_SPLIT_SSA",
        "MLIL_VAR_PHI",
        "MLIL_MEM_PHI",
        "MLIL_ADDRESS_OF",
        "MLIL_CONST",
        "MLIL_CONST_PTR",
        "MLIL_EXTERN_PTR",
        "MLIL_IMPORT",
        "MLIL_FLOAT_CONST",
        "MLIL_ADD",
        "MLIL_SUB",
        "MLIL_MUL",
        "MLIL_AND",
        "MLIL_OR",
        "MLIL_XOR",
        "MLIL_LSL",
        "MLIL_ZX",
        "MLIL_SX",
        "MLIL_NEG",
        "MLIL_NOT",
        "MLIL_CMP_E",
        "MLIL_LOAD_SSA",
        "MLIL_LOAD_STRUCT_SSA",
        "MLIL_STORE_SSA",
        "MLIL_STORE_STRUCT_SSA",
        "MLIL_CALL_SSA",
        "MLIL_CALL_UNTYPED_SSA",
        "MLIL_TAILCALL_SSA",
        "MLIL_TAILCALL_UNTYPED_SSA",
        "MLIL_SYSCALL_SSA",
        "MLIL_SYSCALL_UNTYPED_SSA",
        "MLIL_CALL_PARAM_SSA",
        "MLIL_CALL_OUTPUT_SSA",
        "MLIL_INTRINSIC_SSA",
        "MLIL_MEMORY_INTRINSIC_SSA",
        "MLIL_RET",
        "MLIL_GOTO",
        "MLIL_IF",
        "MLIL_JUMP",
        "MLIL_UNDEF",
    ],
    start=0,
)


class AnalysisState(enum.IntEnum):
    InitialState = 0
    HoldState = 1
    IdleState = 2
    DiscoveryState = 3
    DisassembleState = 4
    AnalyzeState = 5
    ExtendedAnalyzeState = 6


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3
    ExternalPointerValue = 4
    StackFrameOffset = 5
    ReturnAddressValue = 6
    ImportedAddressValue = 7
    InSetOfValues = 13
    NotInSetOfValues = 14


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12
