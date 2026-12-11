/* Object identity and history for the single contextual viewer. */
const ViewerState=(()=>{
  function create(){
    let route=null,history=[],revision=0,session=null;
    const key=value=>JSON.stringify([value?.kind,value?.id,value?.panel]);
    const ticket=()=>({revision,session,route});
    return {
      current:()=>route,
      ticket,
      open(next,reset=false){
        if(next.sessionId!==session){session=next.sessionId;history=[];route=null}
        if(reset)history=[];
        else if(route&&key(route)!==key(next))history.push(route);
        route={...next};revision++;return ticket();
      },
      back(){
        const panel=route?.panel||'art';
        route=history.pop()||{kind:'catalog',panel,sessionId:session};
        revision++;return route;
      },
      matches:value=>Boolean(value)&&value.revision===revision&&value.session===session,
      close(){route=null;history=[];revision++},
    };
  }
  return {create};
})();
if(typeof module!=='undefined')module.exports=ViewerState;
