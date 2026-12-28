"""glam's affine transforms, ``Affine2``, ``Affine3`` and ``Affine3A`` with their ``f64`` forms, as Rust source.

An affine transform is a structure of a matrix and a translation (glam ``src/f32/affine3a.rs``, ``affine2.rs``).
CrossGL has no such type, so the importer adds the structure and the functions a program uses to the program, written
in Rust with glam's formulas, and translates them like the program's own. A structure the program declares under one
of glam's names is the program's own.
"""

from __future__ import annotations

import re

from .RustAst import ASTNode

_SHARED = """
#[derive(Clone, Copy)]
pub struct NAME { pub MATRIX: MAT, pub translation: VEC }
impl NAME {
    pub const IDENTITY: Self = Self { MATRIX: MAT::IDENTITY, translation: VEC::ZERO };
    pub const ZERO: Self = Self { MATRIX: MAT::ZERO, translation: VEC::ZERO };
    pub fn from_translation(translation: VEC) -> Self { Self { MATRIX: MAT::IDENTITY, translation: translation } }
    pub fn from_scale(scale: VEC) -> Self { Self { MATRIX: MAT::from_diagonal(scale), translation: VEC::ZERO } }
    pub fn from_MATN(matrix: MAT) -> Self { Self { MATRIX: matrix, translation: VEC::ZERO } }
    pub fn from_MATN_translation(matrix: MAT, translation: VEC) -> Self {
        Self { MATRIX: matrix, translation: translation }
    }
    pub fn inverse(&self) -> Self {
        let matrix = self.MATRIX.inverse();
        Self { MATRIX: matrix, translation: -(matrix * self.translation) }
    }
    pub fn is_finite(&self) -> bool { self.MATRIX.is_finite() && self.translation.is_finite() }
    pub fn is_nan(&self) -> bool { self.MATRIX.is_nan() || self.translation.is_nan() }
    pub fn abs_diff_eq(&self, rhs: Self, max_abs_diff: SCALAR) -> bool {
        self.MATRIX.abs_diff_eq(rhs.MATRIX, max_abs_diff)
            && self.translation.abs_diff_eq(rhs.translation, max_abs_diff)
    }
}
impl Mul for NAME {
    type Output = NAME;
    fn mul(self, rhs: NAME) -> NAME {
        NAME { MATRIX: self.MATRIX * rhs.MATRIX, translation: self.MATRIX * rhs.translation + self.translation }
    }
}
impl MulAssign for NAME { fn mul_assign(&mut self, rhs: NAME) { *self = *self * rhs; } }
impl Mul<BIG> for NAME { type Output = BIG; fn mul(self, rhs: BIG) -> BIG { self.to_matrix() * rhs } }
impl Mul<NAME> for BIG { type Output = BIG; fn mul(self, rhs: NAME) -> BIG { self * rhs.to_matrix() } }
impl MulAssign<NAME> for BIG { fn mul_assign(&mut self, rhs: NAME) { *self = *self * rhs.to_matrix(); } }
"""

_SPACE = """
impl NAME {
    pub fn from_cols(x_axis: VEC, y_axis: VEC, z_axis: VEC, w_axis: VEC) -> Self {
        Self { MATRIX: MAT::from_cols(x_axis, y_axis, z_axis), translation: w_axis }
    }
    pub fn from_quat(rotation: QUAT) -> Self { Self { MATRIX: MAT::from_quat(rotation), translation: VEC::ZERO } }
    pub fn from_axis_angle(axis: VEC, angle: SCALAR) -> Self {
        Self { MATRIX: MAT::from_axis_angle(axis, angle), translation: VEC::ZERO }
    }
    pub fn from_rotation_x(angle: SCALAR) -> Self {
        Self { MATRIX: MAT::from_rotation_x(angle), translation: VEC::ZERO }
    }
    pub fn from_rotation_y(angle: SCALAR) -> Self {
        Self { MATRIX: MAT::from_rotation_y(angle), translation: VEC::ZERO }
    }
    pub fn from_rotation_z(angle: SCALAR) -> Self {
        Self { MATRIX: MAT::from_rotation_z(angle), translation: VEC::ZERO }
    }
    pub fn from_scale_rotation_translation(scale: VEC, rotation: QUAT, translation: VEC) -> Self {
        let turned = MAT::from_quat(rotation);
        Self {
            MATRIX: MAT::from_cols(turned.x_axis * scale.x, turned.y_axis * scale.y, turned.z_axis * scale.z),
            translation: translation
        }
    }
    pub fn from_rotation_translation(rotation: QUAT, translation: VEC) -> Self {
        Self { MATRIX: MAT::from_quat(rotation), translation: translation }
    }
    pub fn from_mat4(m: BIG) -> Self {
        Self {
            MATRIX: MAT::from_cols(m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate()),
            translation: m.w_axis.truncate()
        }
    }
    pub fn to_scale_rotation_translation(&self) -> (VEC, QUAT, VEC) {
        let sign = self.MATRIX.determinant().signum();
        let scale = VEC::new(
            self.MATRIX.x_axis.length() * sign,
            self.MATRIX.y_axis.length(),
            self.MATRIX.z_axis.length()
        );
        let inverse_scale = scale.recip();
        let rotation = QUAT::from_mat3(&MAT::from_cols(
            self.MATRIX.x_axis * inverse_scale.x,
            self.MATRIX.y_axis * inverse_scale.y,
            self.MATRIX.z_axis * inverse_scale.z
        ));
        (scale, rotation, self.translation)
    }
    pub fn transform_point3(&self, rhs: VEC) -> VEC {
        self.MATRIX.x_axis * rhs.x + self.MATRIX.y_axis * rhs.y + self.MATRIX.z_axis * rhs.z + self.translation
    }
    pub fn transform_vector3(&self, rhs: VEC) -> VEC {
        self.MATRIX.x_axis * rhs.x + self.MATRIX.y_axis * rhs.y + self.MATRIX.z_axis * rhs.z
    }
    pub fn transform_point3a(&self, rhs: VEC) -> VEC { self.MATRIX * rhs + self.translation }
    pub fn transform_vector3a(&self, rhs: VEC) -> VEC { self.MATRIX * rhs }
    pub fn to_matrix(&self) -> BIG {
        BIG::from_cols(
            self.MATRIX.x_axis.extend(0.0),
            self.MATRIX.y_axis.extend(0.0),
            self.MATRIX.z_axis.extend(0.0),
            self.translation.extend(1.0)
        )
    }
}
"""

_PLANE = """
impl NAME {
    pub fn from_cols(x_axis: VEC, y_axis: VEC, z_axis: VEC) -> Self {
        Self { MATRIX: MAT::from_cols(x_axis, y_axis), translation: z_axis }
    }
    pub fn from_angle(angle: SCALAR) -> Self { Self { MATRIX: MAT::from_angle(angle), translation: VEC::ZERO } }
    pub fn from_scale_angle_translation(scale: VEC, angle: SCALAR, translation: VEC) -> Self {
        let turned = MAT::from_angle(angle);
        Self {
            MATRIX: MAT::from_cols(turned.x_axis * scale.x, turned.y_axis * scale.y),
            translation: translation
        }
    }
    pub fn from_angle_translation(angle: SCALAR, translation: VEC) -> Self {
        Self { MATRIX: MAT::from_angle(angle), translation: translation }
    }
    pub fn from_mat3(m: BIG) -> Self {
        Self {
            MATRIX: MAT::from_cols(m.x_axis.truncate(), m.y_axis.truncate()),
            translation: m.z_axis.truncate()
        }
    }
    pub fn from_mat3a(m: BIG) -> Self {
        Self {
            MATRIX: MAT::from_cols(m.x_axis.truncate(), m.y_axis.truncate()),
            translation: m.z_axis.truncate()
        }
    }
    pub fn to_scale_angle_translation(&self) -> (VEC, SCALAR, VEC) {
        let sign = self.MATRIX.determinant().signum();
        let scale = VEC::new(self.MATRIX.x_axis.length() * sign, self.MATRIX.y_axis.length());
        let angle = (-self.MATRIX.y_axis.x).atan2(self.MATRIX.y_axis.y);
        (scale, angle, self.translation)
    }
    pub fn transform_point2(&self, rhs: VEC) -> VEC { self.MATRIX * rhs + self.translation }
    pub fn transform_vector2(&self, rhs: VEC) -> VEC { self.MATRIX * rhs }
    pub fn to_matrix(&self) -> BIG {
        BIG::from_cols(self.MATRIX.x_axis.extend(0.0), self.MATRIX.y_axis.extend(0.0), self.translation.extend(1.0))
    }
}
"""

_NAMES = ("MATRIX", "MATN", "MAT", "VEC", "BIG", "QUAT", "SCALAR", "NAME")
AFFINE_TYPES = {
    f"{prefix}Affine{kind}": dict(
        zip(
            _NAMES,
            (
                f"matrix{size}",
                f"mat{size}",
                f"{prefix}Mat{size}",
                f"{prefix}Vec{size}",
                f"{prefix}Mat{size + 1}",
                f"{prefix}Quat",
                "f64" if prefix else "f32",
                f"{prefix}Affine{kind}",
            ),
        )
    )
    for prefix, kind, size in (
        ("", "2", 2),
        ("", "3", 3),
        ("", "3A", 3),
        ("D", "2", 2),
        ("D", "3", 3),
    )
}
_WORD = re.compile(r"[A-Za-z_]\w*")


def affine_source(name):
    """The Rust source of glam's affine type ``name``."""
    names = AFFINE_TYPES[name]
    text = _SHARED + (_SPACE if "3" in name else _PLANE)
    pattern = re.compile("|".join(_NAMES))
    return pattern.sub(lambda match: names[match[0]], text)


def program_words(root):
    """Every identifier and operator that the tree under ``root`` holds."""
    words, seen, stack = set(), set(), [root]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            words.update(_WORD.findall(value))
            words.add(value)
        elif isinstance(value, dict):
            stack.extend(value)
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set)):
            stack.extend(value)
        elif isinstance(value, ASTNode) and id(value) not in seen:
            seen.add(id(value))
            stack.extend(vars(value).values())
    return words


def add_affine_types(ast, parse):
    """Add the affine types ``ast`` names, and the functions of theirs it uses, as ``parse`` reads them."""
    words = program_words(ast)
    declared = {getattr(struct, "name", None) for struct in ast.structs}
    for name in AFFINE_TYPES:
        if name not in words or name in declared:
            continue
        library = parse(affine_source(name))
        used = _used_functions(library, words)
        for block in library.impl_blocks:
            block.methods = block.functions = [
                function for function in block.functions if id(function) in used
            ]
            block.associated_consts = [
                constant
                for constant in block.associated_consts
                if constant.name in words
            ]
        ast.structs[:0] = library.structs
        ast.impl_blocks.extend(
            block
            for block in library.impl_blocks
            if block.functions or block.associated_consts
        )


def _used_functions(library, words):
    """The functions of ``library`` that a program naming ``words`` can reach."""
    operators = {"mul": "*", "mul_assign": "*="}
    functions = [
        (block, function)
        for block in library.impl_blocks
        for function in block.functions
    ]
    # An operator with the larger matrix needs a program that names that matrix type.
    functions = [
        (block, function)
        for block, function in functions
        if not block.trait_name
        or set(_WORD.findall(f"{block.trait_name} {block.struct_name}"))
        - {"Mul", "MulAssign"}
        <= words
    ]
    words = set(words)
    if words & {"from", "into"}:
        words.add("to_matrix")
    used, grew = set(), True
    while grew:
        grew = False
        for block, function in functions:
            called = (
                operators[function.name] in words or function.name in words
                if block.trait_name
                else function.name in words
            )
            if called and id(function) not in used:
                used.add(id(function))
                words |= program_words(function)
                grew = True
    return used
