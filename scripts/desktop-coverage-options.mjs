export function desktopReportArguments(rawDirectory, reportDirectory, include = 'out/**/*.js') {
  // Bundle source paths are relative to the bundle, not the working directory.
  // Filtering inside v8-to-istanbul can lose zero-hit ranges. Filter the converted
  // application sources when merging with the unit/renderer inventory instead.
  return ['report', '--temp-directory', rawDirectory, '--reports-dir', reportDirectory,
    '--all=false', '--exclude-after-remap=false', `--include=${include}`, '--extension=.js',
    '--reporter=json', '--reporter=json-summary']
}
