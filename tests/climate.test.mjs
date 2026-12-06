import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {joinBoundaryLines, boundaryPath, project, tooltipPosition} from '../web/climate.mjs';

const outlines = JSON.parse(readFileSync(new URL('../Data/region_outlines.json', import.meta.url)));

test('fragmented borders join in either direction without adding diagonal edges', () => {
  const paths = joinBoundaryLines([[[0, 0], [1, 0]], [[1, 1], [1, 0]], [[0, 0], [0, 1]], [[0, 1], [1, 1]]]);
  assert.equal(paths.length, 1);
  assert.equal(paths[0].closed, true);
  assert.equal(paths[0].points.length, 5);
});

test('an incomplete border stays open instead of being filled as a triangle', () => {
  const [path] = joinBoundaryLines([[[-100, 40], [-99, 40], [-99, 41]]]);
  assert.equal(path.closed, false);
  assert.ok(!boundaryPath(path).includes('Z'));
});

test('real region outlines close using precisely the supplied edges', () => {
  const edges = (lines) => lines.flatMap((line) => line.slice(1).map((p, i) => [line[i].join(','), p.join(',')].sort().join('|'))).filter((edge) => {
    const [a, b] = edge.split('|');
    return a !== b;
  }).sort();
  for (const [name, lines] of Object.entries(outlines)) {
    const paths = joinBoundaryLines(lines);
    assert.ok(paths.every((path) => path.closed), name);
    assert.deepEqual(edges(paths.map((path) => path.points)), edges(lines), name);
    assert.ok(paths.length < lines.length, `${name} combines fragments`);
    for (const path of paths) assert.ok(boundaryPath(path).endsWith(' Z'));
  }
});

test('contiguous U.S. borders fit the map viewport and keep west/east ordering', () => {
  for (const lines of Object.values(outlines)) for (const line of lines) for (const point of line) {
    const [x, y] = project(...point);
    assert.ok(x >= 0 && x <= 560 && y >= 0 && y <= 330, `${point}: ${x}, ${y}`);
  }
  assert.ok(project(-122, 40)[0] < project(-74, 40)[0]);
});

test('hover boxes stay inside desktop and narrow viewports at every edge', () => {
  for (const viewport of [{width: 1200, height: 800}, {width: 320, height: 568}]) {
    const size = {width: 250, height: 120};
    for (const anchor of [{x: 0, y: 0}, {x: viewport.width, y: 0}, {x: viewport.width, y: viewport.height}, {x: 0, y: viewport.height}]) {
      const position = tooltipPosition(anchor, size, viewport);
      assert.ok(position.left >= 10 && position.top >= 10);
      assert.ok(position.left + size.width <= viewport.width - 10);
      assert.ok(position.top + size.height <= viewport.height - 10);
    }
  }
});
