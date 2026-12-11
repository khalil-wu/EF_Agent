import test from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {JSDOM} from 'jsdom';
import {flushSync} from 'react-dom';
import {act} from 'react';
import {mount,type Options} from './transcript';

test('native reasoning expires only while thinking and hands off immediately to public text',async t=>{
  t.mock.timers.enable({apis:['setTimeout','Date'],now:Date.now()});
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement,IS_REACT_ACT_ENVIRONMENT:true});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:()=>[],artifactTitle:()=>'',toolLabel:name=>name,formatArgs:()=>'',toolSummary:()=>'',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment(){},openReference(){},openTrace(){},copy(){},retry(){},changed(){}};
  let store:ReturnType<typeof mount>;
  await act(async()=>{store=mount(document.querySelector('#chat')!,options);store.addTurn('reasoning');store.apply({type:'message_started',message_id:'native'})});
  t.after(async()=>{await act(async()=>store.reset());dom.window.close();(globalThis as any).IS_REACT_ACT_ENVIRONMENT=false});
  const push=(text:string,ts=new Date().toISOString(),messageId='native')=>store.apply({type:'reasoning_delta',message_id:messageId,text,ts});
  await act(async()=>push('先检查 <script>标签</script> 与通道。'));
  assert.equal(document.querySelector('.reasoning-text')!.textContent,'先检查 <script>标签</script> 与通道。');
  assert.equal(document.querySelector('.reasoning-text script'),null);
  assert.equal(document.querySelector('.active-status'),null,'one thinking indicator is visible');
  await act(async()=>t.mock.timers.tick(4000));
  await act(async()=>push('再比较清洗前后。'));
  await act(async()=>t.mock.timers.tick(4000));
  assert.match(document.querySelector('.reasoning-text')!.textContent!,/再比较清洗前后。$/);
  await act(async()=>t.mock.timers.tick(800));
  assert.equal(document.querySelector('.reasoning-preview')!.classList.contains('is-fading'),true);
  await act(async()=>t.mock.timers.tick(200));
  assert.equal(document.querySelector('.reasoning-preview'),null);
  await act(async()=>push('新片段。'));
  assert.equal(document.querySelector('.reasoning-text')!.textContent,'新片段。','a fresh segment appears after expiry');
  await act(async()=>store.apply({type:'message_delta',message_id:'native',text:'我先检查通道。'}));
  assert.equal(document.querySelector('.reasoning-preview'),null,'the first public token removes reasoning without advancing the clock');
  await act(async()=>push('晚到的思考。'));
  assert.equal(document.querySelector('.reasoning-preview'),null,'the same message cannot reopen reasoning after public text');
  await act(async()=>{
    store.apply({type:'message_completed',message_id:'native',phase:'commentary'});
    store.apply({type:'message_started',message_id:'final'});
    push('核对最后的结果。',new Date().toISOString(),'final');
  });
  assert.match(document.querySelector('.reasoning-text')!.textContent!,/核对最后的结果/);
  await act(async()=>store.apply({type:'message_delta',message_id:'final',text:'结果已保存。'}));
  assert.equal(document.querySelector('.reasoning-preview'),null,'the first answer token also removes reasoning');
  await act(async()=>{store.apply({type:'message_completed',message_id:'final',phase:'final_answer'});store.finish()});
  assert.match(document.querySelector('[data-message-id="final"]')!.textContent!,/结果已保存/);
  await act(async()=>push('已结束的推理。',new Date().toISOString(),'final'));
  assert.equal(document.querySelector('.reasoning-preview'),null);
  await act(async()=>{store.addTurn('stop');store.apply({type:'message_started',message_id:'stop-native'});push('下一轮思考。',new Date().toISOString(),'stop-native')});
  assert.match(document.querySelector('.reasoning-text')!.textContent!,/下一轮思考/);
  await act(async()=>store.apply({type:'stopped'}));
  assert.equal(document.querySelector('.reasoning-preview'),null,'stopping clears the transient progress');
  await act(async()=>{store.reset();store.addTurn('replay');store.apply({type:'message_started',message_id:'native'});push('旧内容',new Date(Date.now()-10000).toISOString())});
  assert.equal(document.querySelector('.reasoning-preview'),null,'restoring a stream does not flash expired text');
});

test('workspace outputs survive history replay and open one scoped catalog instead of another partial file grid',()=>{
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const opened:unknown[]=[];
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:()=>[],artifactTitle:()=>'',toolLabel:name=>name,formatArgs:()=>'',toolSummary:()=>'',toolVisible:()=>true,openResults:id=>opened.push(id),openArtifact(){},openAttachment(){},openReference:file=>opened.push(file),openTrace(){},copy(){},retry(){},changed(){}};
  const script={workspace_id:'ws_project',path:'results/分析.py',name:'分析.py',kind:'file'};
  const table={workspace_id:'ws_project',path:'results/features.csv',name:'features.csv',kind:'file'};
  let store:ReturnType<typeof mount>;
  flushSync(()=>{store=mount(document.querySelector('#chat')!,options)});
  flushSync(()=>store.hydrate({messages:[
    {role:'user',content:'处理数据并保存结果'},
    {role:'assistant',tool_calls:[{id:'write',function:{name:'write_file',arguments:'{}'}},{id:'edit',function:{name:'edit_file',arguments:'{}'}},{id:'run',function:{name:'run_python',arguments:'{}'}}]},
    {role:'tool',tool_call_id:'write',content:JSON.stringify({status:'ok',workspace_file:script})},
    {role:'tool',tool_call_id:'edit',content:JSON.stringify({status:'ok',workspace_file:script})},
    {role:'tool',tool_call_id:'run',content:JSON.stringify({status:'error',error:{message:'后续图表未完成'},workspace_files:[table]})},
    {role:'assistant',content:'脚本与特征表已保存。'}
  ]}));
  assert.equal(document.querySelectorAll('[data-workspace-file]').length,0);
  document.querySelector<HTMLButtonElement>('.turn-results-link')!.click();
  assert.deepEqual(opened,['turn-history-1']);
  assert.match(document.querySelector('.turn-results-link')!.textContent!,/2 个工作区文件/);
  dom.window.close();
});

test('streaming retains the existing paragraph, source button, image and user text selection across deltas and final classification',()=>{
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const source={title:'研究方法',page:1},artifact={artifact_id:'art_abcdef',kind:'plot'};
  const opened:string[]=[];
  const options:Options={session:()=> 'session',source:id=>id==='k_abcdef'?source:null,artifact:id=>id==='art_abcdef'?artifact:null,sourceTitle:value=>value.title,sourceLocation:()=> '第1页',references:text=>text.includes('k_abcdef')?['k_abcdef']:[],artifactTitle:()=> '功率谱',toolLabel:name=>name,formatArgs:()=> '',toolSummary:()=> '',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment:id=>opened.push(id),openReference(){},openTrace(){},copy(){},retry(){},changed(){}};
  let store:ReturnType<typeof mount>;
  flushSync(()=>{store=mount(document.querySelector('#chat')!,options)});
  flushSync(()=>{store.addUser({text:'请分析。',attachments:[{id:'vid_original',name:'participant.mp4',modality:'video'}]});store.addTurn();store.artifact('art_abcdef');store.apply({type:'message_started',message_id:'msg_live'});store.apply({type:'message_delta',message_id:'msg_live',text:'已完成的第一段。\n\n有依据 [k_abcdef]。\n\n![功率谱](artifact://art_abcdef)\n\n继续输出'})});
  document.querySelector<HTMLButtonElement>('.message-file')!.click();assert.deepEqual(opened,['vid_original']);
  const paragraph=document.querySelector('[data-message-id] p')!,citation=document.querySelector('.citation-ref')!,image=document.querySelector('img.report-image')!;
  citation.setAttribute('aria-expanded','true');
  const range=document.createRange();range.setStart(paragraph.firstChild!,0);range.setEnd(paragraph.firstChild!,3);
  const selection=document.getSelection()!;selection.removeAllRanges();selection.addRange(range);
  const selected=selection.toString();
  for(const text of ['第一批 token','，第二批 token','。\n\n新段落'])flushSync(()=>store.apply({type:'message_delta',message_id:'msg_live',text}));
  flushSync(()=>{store.metadata();store.apply({type:'message_completed',message_id:'msg_live',phase:'final_answer'});store.apply({type:'session_saved'})});
  assert.equal(document.querySelector('[data-message-id] p'),paragraph);
  assert.equal(document.querySelector('.citation-ref'),citation);
  assert.equal(document.querySelector('img.report-image'),image);
  assert.equal(document.querySelectorAll('img').length,1);
  assert.equal(citation.getAttribute('aria-expanded'),'true');
  assert.equal(selection.toString(),selected);
  assert.equal(document.querySelector('[data-message-id]')!.getAttribute('data-phase'),'answer');
  dom.window.close();
});


test('tool disclosure, narrative DOM and scoped detail actions survive streaming without requesting a bottom scroll',()=>{
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  let changes=0;
  const details:(string|undefined)[]=[];
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:()=>[],artifactTitle:()=>'',toolLabel:name=>name,formatArgs:()=> '输入参数',toolSummary:()=> '已生成图表',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment(){},openReference(){},openTrace:id=>details.push(id),copy(){},retry(){},changed(){changes++}};
  let store:ReturnType<typeof mount>;
  flushSync(()=>{store=mount(document.querySelector('#chat')!,options)});
  flushSync(()=>{
    store.addTurn('turn');
    store.message('intro','正在检查数据。','pending',false);
  });
  const paragraph=document.querySelector('[data-message-id="intro"] p');
  flushSync(()=>{
    store.apply({type:'message_completed',message_id:'intro',phase:'commentary'});
    store.tool('plot','plot',{},'running');
  });
  assert.equal(document.querySelector('[data-message-id="intro"] p'),paragraph,'classification must retain the narrative DOM');
  const button=document.querySelector<HTMLButtonElement>('.operation-summary')!;
  const before=changes;
  flushSync(()=>button.click());
  assert.equal(changes,before,'disclosure is not new content and must not request an auto-scroll');
  assert.equal(button.getAttribute('aria-expanded'),'true');
  const detailButton=document.querySelector<HTMLButtonElement>('.step-detail')!;
  assert.equal(detailButton.title,'查看执行详情');
  detailButton.click();
  assert.deepEqual(details,['plot']);
  flushSync(()=>{
    store.tool('plot','plot',{},'done',{});
    store.message('answer','图表已生成。','pending',false);
    store.message('answer','图表已生成。可以预览。','answer',true);
    store.finish();
  });
  assert.equal(document.querySelector('.operation-summary'),button);
  assert.equal(button.getAttribute('aria-expanded'),'true');
  assert.equal(document.querySelector('.operation-details')!.hasAttribute('hidden'),false);
  assert.equal(document.querySelector('.activity-summary')!.getAttribute('aria-expanded'),'true','engaging with steps pins the process open');
  assert.equal(document.querySelectorAll('.turn-process button').length,1,'completed replies expose one process disclosure rather than a second technical-record action');
  const after=changes;
  flushSync(()=>document.querySelector<HTMLButtonElement>('.activity-summary')!.click());
  assert.equal(changes,after);
  assert.equal(document.querySelector('.activity-summary')!.getAttribute('aria-expanded'),'false');
  dom.window.close();
});

test('progress previews expire, completed work stays visible, and the process folds and reopens on request',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement,IS_REACT_ACT_ENVIRONMENT:true});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:()=>[],artifactTitle:()=>'',toolLabel:name=>name,formatArgs:()=>'',toolSummary:()=> '已完成',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment(){},openReference(){},openTrace(){},copy(){},retry(){},changed(){}};
  let store:ReturnType<typeof mount>;
  await act(async()=>{store=mount(document.querySelector('#chat')!,options)});
  t.after(async()=>{await act(async()=>store.finish());dom.window.close();(globalThis as any).IS_REACT_ACT_ENVIRONMENT=false});
  await act(async()=>{store.addTurn('progress');store.message('intro','正在核对采样率。','commentary',true)});
  assert.equal(document.querySelectorAll('.commentary-entry.is-current').length,1);
  await act(async()=>store.tool('prepare','inspect_record',{},'running'));
  assert.equal(document.querySelectorAll('.commentary-entry.is-current').length,1,'public analysis summary remains visible while a tool runs');
  await act(async()=>t.mock.timers.tick(18100));
  assert.equal(document.querySelectorAll('.commentary-entry.is-current').length,0);
  await act(async()=>{store.tool('prepare','inspect_record',{},'done',{});store.tool('measure','analyze_signal',{},'running')});
  assert.equal(document.querySelectorAll('.tool-entry.is-current').length,1);
  assert.equal(document.querySelectorAll('.active-status').length,0,'a visible tool is the only current progress');
  await act(async()=>{store.tool('measure','analyze_signal',{},'done',{});store.message('answer','主峰为 10 Hz。','answer',true);store.finish()});
  assert.equal(document.querySelectorAll('.tool-entry.is-current').length,1);
  await act(async()=>t.mock.timers.tick(5100));
  assert.equal(document.querySelectorAll('.tool-entry.is-current').length,0);
  assert.match(document.querySelector('.answer-entry')!.textContent!,/10 Hz/);
  const entries=()=>document.querySelector('.transcript-entries')!.classList;
  assert.equal(entries().contains('process-open')&&entries().contains('process-brief'),true,'the completed steps stay visible without the narration');
  await act(async()=>document.querySelector<HTMLButtonElement>('.activity-summary')!.click());
  assert.equal(entries().contains('process-open')&&!entries().contains('process-brief'),true,'one click shows the full process');
  assert.match(document.querySelector('.commentary-entry')!.textContent!,/采样率/);
  await act(async()=>document.querySelector<HTMLButtonElement>('.activity-summary')!.click());
  assert.equal(entries().contains('process-open'),false,'the next click folds it');
});

test('expanding one running tool shows its name and current stage once with one progress indicator',async t=>{
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement,IS_REACT_ACT_ENVIRONMENT:true});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:()=>[],artifactTitle:()=>'',toolLabel:()=> '本地信号分析',formatArgs:()=> '质量、频谱与特征',toolSummary:()=>'',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment(){},openReference(){},openTrace(){},copy(){},retry(){},changed(){}};
  let store:ReturnType<typeof mount>;
  await act(async()=>{store=mount(document.querySelector('#chat')!,options)});
  t.after(async()=>{await act(async()=>store.finish());dom.window.close();(globalThis as any).IS_REACT_ACT_ENVIRONMENT=false});
  await act(async()=>{store.addTurn('one-tool');store.tool('features','analyze_signal',{},'running');store.apply({type:'tool_execution_progress',tool_call_id:'features',result:{stage:'features',label:'计算逐窗特征',detail:'synthetic-8ch-60s.npz'}})});
  assert.equal(document.querySelectorAll('.active-status').length,0);
  await act(async()=>document.querySelector<HTMLButtonElement>('.operation-summary')!.click());
  const text=document.querySelector('.operation-group')!.textContent!;
  assert.equal((text.match(/本地信号分析/g)||[]).length,1);
  assert.equal((text.match(/计算逐窗特征/g)||[]).length,1);
  assert.equal(document.querySelectorAll('.operation-group.active,.step.run,.remote-stage.active').length,1);
});

test('a streaming delta re-renders only its own turn, leaving completed turns untouched',()=>{
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const calls:string[]=[];
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:text=>{calls.push(text);return []},artifactTitle:()=>'',toolLabel:name=>name,formatArgs:()=>'',toolSummary:()=>'',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment(){},openReference(){},openTrace(){},copy(){},retry(){},changed(){}};
  let store:ReturnType<typeof mount>;
  flushSync(()=>{store=mount(document.querySelector('#chat')!,options)});
  flushSync(()=>store.hydrate({messages:[
    {role:'user',content:'第一个问题'},
    {role:'assistant',message_id:'m_first',content:'第一轮答案独有内容'},
    {role:'user',content:'第二个问题'},
    {role:'assistant',message_id:'m_second',content:'第二轮答案独有内容'},
  ],running:false}));
  assert.equal(document.querySelectorAll('article.msg.agent').length,2);
  flushSync(()=>{store.addUser({text:'第三个问题'});store.addTurn('live');store.apply({type:'message_started',message_id:'msg_live'})});
  flushSync(()=>store.apply({type:'message_delta',message_id:'msg_live',text:'首段流式文本'}));
  calls.length=0;
  flushSync(()=>store.apply({type:'message_delta',message_id:'msg_live',text:'新的流式文本'}));
  assert.equal(calls.some(text=>text.includes('第一轮答案')||text.includes('第二轮答案')),false,'older turns must not re-render on a delta');
  assert.match(document.querySelector('[data-message-id="msg_live"]')!.textContent!,/新的流式文本/);
  dom.window.close();
});

test('a fenced code block renders a copy button that writes the block text to the clipboard',async t=>{
  const dom=new JSDOM('<div id="chat"></div>',{url:'http://localhost/'});
  Object.assign(globalThis,{window:dom.window,document:dom.window.document,HTMLElement:dom.window.HTMLElement,IS_REACT_ACT_ENVIRONMENT:true});
  (globalThis as any).IconSystem=createRequire(import.meta.url)('../../gateway/internal/server/static/icons.js');
  const copied:string[]=[];
  Object.defineProperty(globalThis,'navigator',{value:{clipboard:{writeText:(text:string)=>{copied.push(text);return Promise.resolve()}}},configurable:true});
  t.after(()=>{dom.window.close();delete (globalThis as any).navigator;(globalThis as any).IS_REACT_ACT_ENVIRONMENT=false});
  const options:Options={session:()=> 'session',source:()=>null,artifact:()=>null,sourceTitle:()=>'',sourceLocation:()=>'',references:()=>[],artifactTitle:()=>'',toolLabel:()=>'',formatArgs:()=>'',toolSummary:()=>'',toolVisible:()=>true,openResults(){},openArtifact(){},openAttachment(){},openReference(){},openTrace(){},copy(){},retry(){},changed(){}};
  const store=mount(document.querySelector('#chat')!,options);
  await act(async()=>{store.addUser({text:'写一段代码'});store.addTurn();store.apply({type:'message_started',message_id:'code'});store.apply({type:'message_delta',message_id:'code',text:'```python\nimport numpy as np\nprint(np.mean([1,2]))\n```'});store.apply({type:'message_completed',message_id:'code',phase:'final_answer'});store.finish()});
  const button=document.querySelector<HTMLButtonElement>('.code-block>.code-copy');
  assert.ok(button,'the copy control renders on every fenced block');
  assert.equal(button.title,'复制代码');
  await act(async()=>button.click());
  const pre=document.querySelector('.code-block pre')!;
  assert.equal(copied.length,1);
  assert.equal(copied[0],pre.textContent);
  assert.match(copied[0],/import numpy as np/);
});
