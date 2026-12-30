import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateTraces, prefixMetrics, stepIndex, updateFrame } from '../core.mjs';

test('prefix metrics use the shared 3D geometry', () => {
  const points = [[0,0,0], [1,0,0], [0,1,0]];
  const metrics = prefixMetrics(points, [0,1], [0,2], 2);
  assert.equal(metrics.overlap, .5);
  assert.equal(metrics.radius, 1);
  assert.equal(prefixMetrics(points, [0], [0], 0).radius, null);
});
test('playback clamps at either endpoint', () => {
  assert.equal(stepIndex(64, 1, 64), 64);
  assert.equal(stepIndex(0, -1, 64), 0);
});
test('exported native traces satisfy every sequence contract', async () => {
  const data = JSON.parse(await readFile(new URL('../traces.json', import.meta.url), 'utf8'));
  assert.equal(validateTraces(data), true);
  assert.equal(data.provenance.hilbert, 'Skilling XYZ MSB-first');
  assert.equal(data.provenance.morton, 'XYZ bit interleave, x at 3i');
  assert.equal(data.datasets.length, 3);
  for (const dataset of data.datasets) {
    assert.equal(dataset.methods.length, 6);
    for (const method of dataset.methods) {
      assert.equal(method.steps.length, dataset.sample_count);
      assert.equal(updateFrame(method, 0, dataset.points.length, 16), null);
      if (method.id === 'random') {
        assert.equal(updateFrame(method, 1, dataset.points.length, 16), null);
        continue;
      }
      let evaluated = 0, skipped = 0;
      for (const [k, stats] of method.steps.entries()) {
        const frame = updateFrame(method, k+1, dataset.points.length, 16);
        assert.equal(frame.e + frame.b + frame.s + frame.r, dataset.points.length);
        evaluated += frame.e;
        skipped += frame.b;
        assert.equal(evaluated, stats.distance_evals);
        assert.equal(skipped, stats.bitexit_skips ?? 0);
        if (method.order.length) assert.equal(frame.active.length * 16 + frame.r, 512);
        for (const bucket of frame.active) assert.ok(bucket.every(i => frame.mask[i] !== 'r'));
      }
    }
  }
});
test('bad trace indices are rejected', () => {
  assert.throws(() => validateTraces({schema_version: 2, provenance:{bucket_size:16},
    datasets: [{points:[[0,0,0]],sample_count:1,methods:[{id:'bad',indices:[8]}]}]}), /Index outside cloud/);
});
