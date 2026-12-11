import ts from 'typescript'

// Ask the compiler, rather than guessing from filenames or excluding low-coverage files.
// Type-only .ts modules have no runtime statements, just an optional empty export.
export function hasRuntimeCode(source, fileName) {
  const emitted = ts.transpileModule(source, { fileName, compilerOptions: {
    target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext,
    jsx: ts.JsxEmit.ReactJSX, removeComments: true
  } }).outputText
  const ast = ts.createSourceFile(fileName + '.js', emitted, ts.ScriptTarget.Latest, true)
  return ast.statements.some(statement => !ts.isEmptyStatement(statement) && !(
    ts.isExportDeclaration(statement) && !statement.moduleSpecifier &&
    statement.exportClause && ts.isNamedExports(statement.exportClause) && !statement.exportClause.elements.length
  ))
}

export function removeTypeOnlyCoverage(map, readSource) {
  for (const path of map.files()) {
    const source = readSource(path)
    if (source !== undefined && !hasRuntimeCode(source, path)) {
      const file = map.fileCoverageFor(path)
      Object.assign(file.data, { statementMap: {}, s: {}, fnMap: {}, f: {}, branchMap: {}, b: {} })
    }
  }
  return map
}
