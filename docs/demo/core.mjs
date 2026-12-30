export function stepIndex(current, delta, limit) {
  return Math.max(0, Math.min(limit, current + delta));
}

export function validateTraces(data) {
  if (data.schema_version !== 2 || !Array.isArray(data.datasets) || !data.datasets.length) throw Error('Unsupported trace file');
  if (!Number.isInteger(data.provenance?.bucket_size) || data.provenance.bucket_size < 1) throw Error('Invalid bucket size');
  for (const dataset of data.datasets) {
    if (!dataset.points?.length || !dataset.methods?.length || !Number.isInteger(dataset.sample_count) || dataset.sample_count < 1) throw Error('Incomplete dataset');
    if (dataset.points.some(p => p.length !== 3 || p.some(x => !Number.isFinite(x)))) throw Error('Invalid geometry');
    const ids = new Set();
    for (const method of dataset.methods) {
      if (ids.has(method.id)) throw Error('Duplicate method');
      ids.add(method.id);
      if (method.indices.length !== dataset.sample_count || new Set(method.indices).size !== dataset.sample_count) throw Error('Invalid sequence');
      if (method.indices.some(i => !Number.isInteger(i) || i < 0 || i >= dataset.points.length)) throw Error('Index outside cloud');
      const n = dataset.points.length;
      if (!['random','vanilla'].includes(method.id) && (method.frames?.length !== dataset.sample_count ||
          method.frames.some(mask => mask.length !== n || /[^rebs]/.test(mask)))) throw Error('Invalid update masks');
      if (method.id.endsWith('_cpp') && (method.order?.length !== n || new Set(method.order).size !== n ||
          method.order.some(i => !Number.isInteger(i) || i < 0 || i >= n))) throw Error('Invalid curve order');
    }
  }
  return true;
}

export function updateFrame(method, step, n, bucketSize) {
  if (!step || method.id === 'random') return null;
  const mask = method.id === 'vanilla' ? 'e'.repeat(n) : method.frames[step-1];
  const frame = {mask, e:0, b:0, r:0, s:0, active:[], buckets:[]};
  for (const decision of mask) frame[decision]++;
  for (let start=0; start<method.order.length; start+=bucketSize) {
    const indices = method.order.slice(start, start+bucketSize);
    const retained = mask[indices[0]] !== 'r';
    frame.buckets.push(retained);
    if (retained) frame.active.push(indices);
  }
  return frame;
}

export function prefixMetrics(points, indices, reference, count) {
  const selected = new Set(indices.slice(0, count));
  const expected = new Set(reference.slice(0, count));
  if (!count) return {radius: null, overlap: null, distances: points.map(() => 0)};
  const distances = points.map(p => {
    let nearest = Infinity;
    for (const i of selected) {
      const q = points[i];
      nearest = Math.min(nearest, (p[0]-q[0])**2 + (p[1]-q[1])**2 + (p[2]-q[2])**2);
    }
    return Math.sqrt(nearest);
  });
  return {radius: Math.max(...distances), overlap: [...selected].filter(i => expected.has(i)).length / count, distances};
}
