"""Confere se os marcadores de conceito do código batem com as seções do CONCEITOS.md.

Uso (a partir da raiz do repositório):
    python -m scripts.check_refs
    python -m scripts.check_refs --root outro/repo --doc outro/CONCEITOS.md

No código, um marcador é um comentário com o identificador entre colchetes:
`#`, um espaço opcional e `[Cxx]`, onde xx são dois dígitos. No CONCEITOS.md,
cada conceito tem um título de nível 2 que começa com `## Cxx` (no projeto,
`## Cxx — Nome do conceito`).

Imprime cada marcador sem seção (com arquivo:linha) e cada seção sem marcador.
Sai com código 1 se houver alguma diferença e 0 se estiver tudo certo.
"""

import argparse
import re
import sys
from pathlib import Path

# Pastas do repositório onde procuramos marcadores nos arquivos .py.
CODE_DIRS = ("charrnn", "scripts", "tests")
DOC_NAME = "CONCEITOS.md"

# Comentário com o identificador: "#", espaços opcionais, "[C", dois dígitos e "]".
MARKER_PATTERN = re.compile(r"#\s*\[(C\d{2})\]")
# Título de seção no início da linha: "## " seguido do identificador.
SECTION_PATTERN = re.compile(r"^##\s+(C\d{2})\b")


def python_files(root):
    """Lista, em ordem, os .py das pastas de código que existem dentro de `root`."""
    root = Path(root)
    files = []
    for dir_name in CODE_DIRS:
        code_dir = root / dir_name
        if code_dir.is_dir():
            files.extend(sorted(code_dir.rglob("*.py")))
    return files


def find_code_markers(paths):
    """Acha os marcadores nos arquivos dados.

    Devolve um dict {identificador: [(caminho, número da linha), ...]}. O mesmo
    conceito pode aparecer em várias linhas e em vários arquivos.
    """
    markers = {}
    for path in paths:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            for match in MARKER_PATTERN.finditer(line):
                markers.setdefault(match.group(1), []).append((Path(path), line_number))
    return markers


def find_doc_sections(path):
    """Acha os títulos de conceito no CONCEITOS.md.

    Devolve um dict {identificador: número da linha do título}.
    """
    sections = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        match = SECTION_PATTERN.match(line)
        if match:
            sections.setdefault(match.group(1), line_number)
    return sections


def compare(markers, sections):
    """Compara os identificadores do código com os do documento.

    Devolve duas listas ordenadas: identificadores com marcador e sem seção, e
    identificadores com seção e sem marcador.
    """
    without_section = sorted(set(markers) - set(sections))
    without_marker = sorted(set(sections) - set(markers))
    return without_section, without_marker


def relative(path, root):
    """Caminho relativo à raiz, para as mensagens ficarem curtas."""
    try:
        return Path(path).relative_to(root)
    except ValueError:
        return Path(path)


def report(markers, sections, root, doc_path):
    """Imprime as diferenças e o resumo; devolve o número de diferenças."""
    without_section, without_marker = compare(markers, sections)

    for concept_id in without_section:
        for path, line_number in markers[concept_id]:
            print(
                f"Marcador sem seção: {concept_id} em "
                f"{relative(path, root)}:{line_number} (falta '## {concept_id} — ...' no {doc_path.name})"
            )
    for concept_id in without_marker:
        print(
            f"Seção sem marcador: {concept_id} em "
            f"{relative(doc_path, root)}:{sections[concept_id]} (nenhum comentário com [{concept_id}] no código)"
        )

    differences = len(without_section) + len(without_marker)
    if differences:
        print(
            f"ERRO: {len(without_section)} conceito(s) sem seção e "
            f"{len(without_marker)} seção(ões) sem marcador"
        )
    elif len(sections) == 1:
        print("OK: 1 conceito, com marcador e seção")
    else:
        print(f"OK: {len(sections)} conceitos, todos com marcador e seção")
    return differences


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Confere se os marcadores [Cxx] do código batem com as seções do CONCEITOS.md."
    )
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="raiz do repositório (padrão: pasta atual)"
    )
    parser.add_argument(
        "--doc", type=Path, default=None, help=f"arquivo de conceitos (padrão: <root>/{DOC_NAME})"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = args.root
    doc_path = args.doc if args.doc is not None else root / DOC_NAME

    if not doc_path.is_file():
        print(f"ERRO: {doc_path} não existe")
        return 1

    markers = find_code_markers(python_files(root))
    sections = find_doc_sections(doc_path)
    differences = report(markers, sections, root, doc_path)
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
