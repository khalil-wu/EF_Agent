import '../bridge/projection.js';

export type Phase = 'pending' | 'commentary' | 'answer' | 'partial' | 'candidate' | 'rejected';
declare const TranscriptProjection:{messageKind:(message:any)=>string;imageReferences:(text:string)=>string[]};
export type Message = {type:'message';id:string;text:string;phase:Phase;done:boolean};
export type Progress = {stage:string;label:string;detail:string;ts?:string};
export const REASONING_PREVIEW_MS=5000;
export type ReasoningPreview = {messageId:string;text:string;updatedAt:number};
export type Tool = {type:'tool';id:string;name:string;args:any;status:'preparing'|'running'|'done'|'error'|'interrupted';result?:any;progress?:Progress[]};
export type Turn = {type:'turn';id:string;entries:(Message|Tool)[];artifacts:string[];running:boolean;open?:boolean;waiting:boolean;stopped:boolean;disconnected?:boolean;error?:string;runId?:string;status?:string;stopReason?:string;finalMessageId?:string;activity?:'thinking';reasoning?:ReasoningPreview;startedAt?:number;finishedAt?:number};
export type FileReference = {workspace_id?:string;manifest_id?:string;path?:string;name:string;kind:string;excluded?:boolean};
export type User = {type:'user';id:string;text:string;attachments:{id:string;name:string;modality:string}[];references:FileReference[];questions:string[]};
export type Row = User|Turn;
export type Event = {type:string;message_id?:string;tool_call_id?:string;tool_name?:string;text?:string;phase?:string;args?:any;result?:any;is_error?:boolean;[key:string]:any};
export type State = {rows:Row[];metadataVersion:number;contentVersion:number};
const phase = (value:string):Phase => TranscriptProjection.messageKind({role:'assistant',phase:value||'unknown'}) as Phase;
const internalMessage=(value:any)=>TranscriptProjection.messageKind(value)==='internal';
export const imageReferences=(text:string)=>TranscriptProjection.imageReferences(text);

export function createTranscriptStore(options:{schedule?:(flush:()=>void)=>void}={}){
  let state:State={rows:[],metadataVersion:0,contentVersion:0},counter=0,current:string|null=null,scheduled=false;
  const sequences=new Map<string,number>();
  const listeners=new Set<()=>void>();
  function flush(){if(!scheduled)return;scheduled=false;for(const listener of listeners)listener()}
  function emit(deferred=false){if(deferred&&options.schedule){if(!scheduled){scheduled=true;options.schedule(flush)}return}scheduled=false;for(const listener of listeners)listener()}
  function update(id:string,change:(turn:Turn)=>Turn,content=true,deferred=false){state={...state,contentVersion:state.contentVersion+Number(content),rows:state.rows.map(row=>row.id===id?change(row as Turn):row)};emit(deferred)}
  function turn(){if(!current)addTurn();return state.rows.find(row=>row.id===current) as Turn}
  function addTurn(id='turn-'+(++counter),running=true){current=id;state={...state,contentVersion:state.contentVersion+1,rows:[...state.rows.map(row=>row.type==='turn'?{...row,running:false,reasoning:undefined}:row),{type:'turn',id,entries:[],artifacts:[],running,waiting:false,stopped:false,startedAt:running?Date.now():undefined}]};emit();return id}
  function addUser(view:any,id='user-'+(++counter)){current=null;state={...state,contentVersion:state.contentVersion+1,rows:[...state.rows.map(row=>row.type==='turn'&&row.waiting?{...row,waiting:false}:row),{type:'user',id,text:view.text,attachments:view.attachments||[],references:view.references||[],questions:view.questions||[]}]};emit()}
  function owner(id:string){return state.rows.find(row=>row.type==='turn'&&row.entries.some(entry=>entry.id===id)) as Turn|undefined}
  function message(id:string,text:string,kind:Phase,done:boolean,deferred=false,target?:Turn){const active=owner(id)||target||turn();const existing=active.entries.find(entry=>entry.id===id);update(active.id,row=>({...row,reasoning:undefined,entries:existing?row.entries.map(entry=>entry.id===id?{...entry,text,phase:kind,done} as Message:entry):[...row.entries,{type:'message',id,text,phase:kind,done}]}),true,deferred)}
  function tool(id:string,name:string,args:any,status:Tool['status'],result?:any,messageId?:string){const active=owner(id)||owner(messageId!)||turn(),existing=active.entries.find(entry=>entry.id===id);update(active.id,row=>({...row,reasoning:undefined,entries:existing?row.entries.map(entry=>entry.id===id?{...entry,name,args:args??(entry as Tool).args,status,result,progress:result?.execution_progress||(entry as Tool).progress} as Tool:entry):[...row.entries,{type:'tool',id,name,args,status,result,progress:result?.execution_progress}]}))}
  function artifact(id:string,messageId?:string){
    const source=owner(messageId!);
    if(source?.entries.some(entry=>entry.id===messageId&&entry.type==='tool'&&entry.name==='read_artifact')||state.rows.some(row=>row.type==='turn'&&row.artifacts.includes(id)))return;
    const active=source||turn();update(active.id,row=>({...row,artifacts:[...row.artifacts,id]}));
  }
  function finish(error?:string,id=current){if(!id)return;update(id,row=>({...row,running:false,activity:undefined,reasoning:undefined,finishedAt:row.running?Date.now():row.finishedAt,error:error||row.error,entries:row.entries.map(entry=>entry.type==='message'&&!entry.done?{...entry,phase:'partial',done:true}:entry.type==='tool'&&(entry.status==='preparing'||entry.status==='running')?{...entry,status:'interrupted'}:entry)}))}
  function applyRun(record:any,target:Turn){finish(undefined,target.id);update(target.id,row=>({...row,runId:record.id,status:record.status,stopReason:record.reason,finalMessageId:record.final_message_id,stopped:record.status==='interrupted',waiting:record.status==='waiting_for_user',finishedAt:record.finished_at?Date.parse(record.finished_at):row.finishedAt}))}
  function apply(event:Event){
    if(event.visibility==='internal')return;
    if(event.run_id&&event.sequence){if(event.sequence<=(sequences.get(event.run_id)||0))return;sequences.set(event.run_id,event.sequence)}
    let target=owner(event.message_id!)||owner(event.tool_call_id!)||state.rows.filter((row):row is Turn=>row.type==='turn'&&row.runId===event.run_id&&Boolean(event.run_id)).at(-1);
    if(event.run_id&&!current&&['agent_start','turn_start','message_started'].includes(event.type)){
      const active=turn();update(active.id,row=>({...row,runId:event.run_id}));target=owner(event.message_id!)||turn();
    }
    if(event.run_id&&!target){
      if(['agent_start','turn_start','message_started'].includes(event.type)){
        const active=turn();
        if(!active.runId){update(active.id,row=>({...row,runId:event.run_id}));target=turn()}
      }else if(['error','stopped','run_finished','session_saved'].includes(event.type))return;
    }
    if(target?.status&&target.status!=='running'&&event.type!=='session_saved'&&event.type!=='run_finished')return;
    switch(event.type){
      case 'agent_start':case 'turn_start':{const active=target||turn();update(active.id,row=>({...row,running:true,status:'running'}));break}
      case 'message_started':message(event.message_id!,'','pending',false,false,target);break;
      case 'model_activity':{const active=owner(event.message_id!)||turn();update(active.id,row=>({...row,activity:'thinking'}),true,true);break}
      case 'reasoning_delta':{
        const updatedAt=Date.parse(event.ts);
        if(Date.now()-updatedAt>=REASONING_PREVIEW_MS)break;
        const active=owner(event.message_id!),item=active?.entries.find(entry=>entry.id===event.message_id) as Message|undefined;
        if(!active||!item||!active.running||active.waiting||item.done||item.phase!=='pending'||item.text)break;
        update(active.id,row=>({...row,reasoning:{messageId:event.message_id!,text:((row.reasoning&&row.reasoning.messageId===event.message_id&&updatedAt-row.reasoning.updatedAt<REASONING_PREVIEW_MS?row.reasoning.text:'')+event.text!).slice(-600),updatedAt}}),false,true);
        break;
      }
      case 'message_delta':{const item=owner(event.message_id!)?.entries.find(entry=>entry.id===event.message_id) as Message|undefined;message(event.message_id!,(item?.text||'')+event.text!,item?.phase||'pending',false,true,target);break}
      case 'message_phase':case 'message_completed':{const item=owner(event.message_id!)?.entries.find(entry=>entry.id===event.message_id) as Message|undefined;message(event.message_id!,event.text??item?.text??'',phase(event.phase!),event.type==='message_completed',false,target);break}
      case 'tool_call_started':tool(event.tool_call_id!,event.tool_name!,{},'preparing',undefined,event.message_id);break;
      case 'tool_execution_start':tool(event.tool_call_id!,event.tool_name!,typeof event.args==='string'?JSON.parse(event.args):event.args,'running',undefined,event.message_id);break;
      case 'tool_execution_progress':{const active=owner(event.tool_call_id!);if(!active)break;update(active.id,row=>({...row,entries:row.entries.map(entry=>entry.id===event.tool_call_id?{...entry,progress:(entry as Tool).progress?.some(stage=>stage.stage===event.result.stage)?(entry as Tool).progress!.map(stage=>stage.stage===event.result.stage?event.result:stage):[...((entry as Tool).progress||[]),event.result]} as Tool:entry)}),true,true);break}
      case 'tool_execution_end':{const item=owner(event.tool_call_id!)?.entries.find(entry=>entry.id===event.tool_call_id) as Tool;if(item)tool(item.id,event.tool_name!,item.args,event.is_error?'error':'done',event.result);break}
      case 'artifact_ready':artifact(event.result.artifact_id,event.tool_call_id||event.message_id);break;
      case 'user_input_requested':{const active=turn();update(active.id,row=>({...row,waiting:true,reasoning:undefined}));break}
      case 'error':{const active=target||turn();finish(event.text,active.id);update(active.id,row=>({...row,status:'failed'}));break}
      case 'stopped':{const active=target||turn();finish(undefined,active.id);update(active.id,row=>({...row,stopped:true,status:'interrupted',stopReason:event.reason||'user_cancelled'}));break}
      case 'run_finished':applyRun(event.result,target||turn());break;
      case 'session_saved':{const active=target||turn();finish(undefined,active.id);if(!active.status||active.status==='running')update(active.id,row=>({...row,status:row.error?'failed':row.stopped?'interrupted':row.waiting?'waiting_for_user':row.entries.some(entry=>entry.type==='message'&&entry.phase==='answer')?'completed':'interrupted'}));break}
    }
  }
  function hydrate(snapshot:any){
    state={rows:[],metadataVersion:state.metadataVersion+1,contentVersion:state.contentVersion+1};current=null;counter=0;sequences.clear();
    const runs=new Map<string,any>((snapshot.runs||[]).map((run:any)=>[run.id,run]));
    const messageRuns=new Map<string,string>((snapshot.runs||[]).flatMap((run:any)=>(run.message_ids||[]).map((id:string)=>[id,run.id])));
    const tools=new Map<string,{name:string;args:any}>();
    let lastUserAt:number|undefined;
    (snapshot.messages||[]).forEach((value:any,index:number)=>{
      if(internalMessage(value))return;
      if(value.role==='user'){
        lastUserAt=value.ts?Date.parse(value.ts):undefined;
        if(current)finish();addUser(value.presentation||{text:value.content},'user-history-'+index);return;
      }
      if(value.role==='assistant'){
        if(!current){const id=addTurn('turn-history-'+index,false);if(lastUserAt!==undefined)update(id,row=>({...row,startedAt:lastUserAt}))}
        if(value.ts&&current){const at=Date.parse(value.ts);if(!Number.isNaN(at))update(current,row=>({...row,finishedAt:at}))}
        const runId=messageRuns.get(value.message_id);
        if(runId&&current){const active=turn();if(active.runId&&active.runId!==runId){finish();addTurn('turn-history-'+index,false)}update(current!,row=>({...row,runId}))}
        const next=snapshot.messages[index+1];
        const superseded=value.phase==='commentary'&&next?.role==='user'&&internalMessage(next)&&/^\s*<reflection>/.test(next.content);
        const kind=superseded?'candidate':TranscriptProjection.messageKind(value) as Phase;
        message(value.message_id||'message-history-'+index,value.content||'',kind,true);
        for(const call of value.tool_calls||[]){const args=call.arguments_error?{}:typeof call.function.arguments==='string'?JSON.parse(call.function.arguments):call.function.arguments;tools.set(call.id,{name:call.function.name,args});tool(call.id,call.function.name,args,call.arguments_error?'error':'preparing',call.arguments_error?{status:'error',error:{code:'bad_args',message:call.arguments_error}}:undefined)}
      }
      if(value.role==='tool'&&tools.has(value.tool_call_id)){let parsed;try{parsed=JSON.parse(value.content)}catch{parsed={status:'error',error:{code:'unreadable_result',message:'工具结果无法解析'}}}const result={...parsed,...value.tool_presentation},call=tools.get(value.tool_call_id)!;tool(value.tool_call_id,call.name,call.args,result.status==='error'?'error':'done',result);if(result.artifact)artifact(result.artifact.artifact_id,value.tool_call_id);for(const item of result.artifacts||[])artifact(item.artifact_id,value.tool_call_id);for(const item of result.result_links||[])artifact(item.artifact_id,value.tool_call_id)}
    });
    if(snapshot.running){const active=turn();update(active.id,row=>({...row,running:true,startedAt:snapshot.live?.started_at?Date.parse(snapshot.live.started_at):Date.now()}))}else if(current||snapshot.last_error||snapshot.last_stopped){turn();finish(snapshot.last_error)}
    if(snapshot.pending_input){const active=turn();update(active.id,row=>({...row,waiting:true}))}
    if(current&&snapshot.last_stopped)update(current,row=>({...row,stopped:true,status:'interrupted',stopReason:snapshot.last_stop_reason||'unknown'}));
    for(const row of state.rows)if(row.type==='turn'&&row.runId&&runs.has(row.runId)){const record=runs.get(row.runId);if(record.status!=='running'){const last=state.rows.filter((entry):entry is Turn=>entry.type==='turn'&&entry.runId===row.runId).at(-1);if(last?.id===row.id)applyRun(record,row);else finish(undefined,row.id)}}
    emit();
  }
  return {getSnapshot:()=>state,subscribe(listener:()=>void){listeners.add(listener);return()=>listeners.delete(listener)},hydrate,addUser,addTurn,message,tool,artifact,apply,finish,
    connectionLost(){if(current)update(current,row=>({...row,disconnected:true,reasoning:undefined}),false)},
    reset(){state={rows:[],metadataVersion:state.metadataVersion+1,contentVersion:state.contentVersion+1};current=null;counter=0;sequences.clear();emit()},
    toggle(id:string){update(id,row=>({...row,open:!(row.open??row.waiting)}),false)},
    engage(id:string){const row=state.rows.find(item=>item.id===id) as Turn;if(row.open!==true)update(id,turn=>({...turn,open:true}),false)},
    metadata(){state={...state,metadataVersion:state.metadataVersion+1};emit()}
  };
}
