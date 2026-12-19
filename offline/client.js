const engineSource=/*ENGINE*/
let engine
async function request(moves,sims=0){
  if(!engine){
    const url=URL.createObjectURL(new Blob([engineSource],{type:'text/javascript'}))
    try{engine=new Worker(url)}finally{URL.revokeObjectURL(url)}
  }
  // The board locks controls while a single request is pending.
  return new Promise((resolve,reject)=>{
    engine.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data)
    engine.onerror=err=>{
      engine.terminate()
      engine=null
      reject(err)
    }
    engine.postMessage({moves,sims})
  })
}
