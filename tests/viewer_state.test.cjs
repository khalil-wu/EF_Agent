const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const vm=require('node:vm');
const context={module:{exports:{}}};
vm.runInNewContext(readFileSync(require.resolve('../frontend/bridge/viewer-state.js'),'utf8'),context);
const {create}=context.module.exports;

test('the contextual viewer returns through actual objects instead of an unrelated catalog',()=>{
  const viewer=create();
  viewer.open({kind:'catalog',panel:'art',sessionId:'a'},true);
  viewer.open({kind:'artifact',id:'plot-a',panel:'art',sessionId:'a'});
  viewer.open({kind:'source',id:'source-a',panel:'know',sessionId:'a'});
  assert.equal(viewer.back().id,'plot-a');
  assert.equal(viewer.back().kind,'catalog');
});

test('switching object, closing, and changing session invalidate async ownership',()=>{
  const viewer=create();
  const first=viewer.open({kind:'artifact',id:'same',sessionId:'a'});
  const second=viewer.open({kind:'artifact',id:'new',sessionId:'a'});
  assert.equal(viewer.matches(first),false);assert.equal(viewer.matches(second),true);
  viewer.close();assert.equal(viewer.matches(second),false);
  viewer.open({kind:'artifact',id:'same',sessionId:'b'});
  assert.equal(viewer.matches(first),false);
  assert.equal(viewer.back().kind,'catalog','another conversation cannot inherit the prior object history');
});
