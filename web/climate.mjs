// The source map contains connected boundary fragments, not standalone polygons.
// Join only matching endpoints; never invent an edge to close an open fragment.
export function joinBoundaryLines(lines) {
  const key = (point) => point.join(',');
  const remaining = lines
    .filter((line) => line.length > 1 && line.some((point) => key(point) !== key(line[0])))
    .map((line) => line.map((point) => [...point]));
  const paths = [];
  while (remaining.length) {
    const points = remaining.shift();
    while (key(points[0]) !== key(points[points.length - 1])) {
      const end = key(points[points.length - 1]);
      const next = remaining.findIndex((line) => key(line[0]) === end || key(line[line.length - 1]) === end);
      if (next < 0) break;
      const line = remaining.splice(next, 1)[0];
      if (key(line[0]) !== end) line.reverse();
      points.push(...line.slice(1));
    }
    paths.push({points, closed: key(points[0]) === key(points[points.length - 1])});
  }
  return paths;
}

// Albers equal-area projection for the contiguous U.S.; shared by borders/sites.
export function project(lon, lat) {
  const rad = Math.PI / 180;
  const phi1 = 29.5 * rad, phi2 = 45.5 * rad, phi0 = 38 * rad;
  const n = (Math.sin(phi1) + Math.sin(phi2)) / 2;
  const c = Math.cos(phi1) ** 2 + 2 * n * Math.sin(phi1);
  const rho = Math.sqrt(c - 2 * n * Math.sin(lat * rad)) / n;
  const rho0 = Math.sqrt(c - 2 * n * Math.sin(phi0)) / n;
  const theta = n * (lon + 96) * rad;
  return [280 + 590 * rho * Math.sin(theta), 172 - 590 * (rho0 - rho * Math.cos(theta))];
}

export function boundaryPath({points, closed}) {
  return points.map(([lon, lat], i) => `${i ? 'L' : 'M'}${project(lon, lat).map((value) => value.toFixed(2)).join(',')}`).join(' ') + (closed ? ' Z' : '');
}

export function tooltipPosition(anchor, size, viewport) {
  const gap = 12, edge = 10;
  const maxX = Math.max(edge, viewport.width - size.width - edge);
  const maxY = Math.max(edge, viewport.height - size.height - edge);
  const above = anchor.y - size.height - gap;
  return {
    left: Math.max(edge, Math.min(anchor.x + gap, maxX)),
    top: Math.max(edge, Math.min(above >= edge ? above : anchor.y + gap, maxY)),
  };
}
