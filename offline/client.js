// Keep a single copy of the network for Worker and file:// fallback.
function bootEngine(self){
/*ENGINE*/
  return play
}
let engine, localPlay
function onPage(data){
  if(!localPlay)localPlay=bootEngine({})
  return localPlay(data)
}
async function request(moves,sims=0){
  const data={moves,sims}
  if(localPlay)return localPlay(data)
  if(!engine){
    try{
      const script='('+bootEngine.toString()+')(self)'
      const url=URL.createObjectURL(new Blob([script],{type:'text/javascript'}))
      try{engine=new Worker(url)}finally{URL.revokeObjectURL(url)}
    }catch{
      return onPage(data)
    }
  }
  return new Promise((resolve,reject)=>{
    engine.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data)
    engine.onerror=()=>{
      engine.terminate()
      engine=null
      try{resolve(onPage(data))}catch(err){reject(err)}
    }
    engine.postMessage(data)
  })
}
