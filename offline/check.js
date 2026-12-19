// A tiny DOM and Worker harness for testing the generated file without a server.
const fs=require('node:fs')
const vm=require('node:vm')
const assert=require('node:assert/strict')
const {resolveObjectURL}=require('node:buffer')
const html=fs.readFileSync(process.argv[2],'utf8')
const script=html.split('<script>')[1].split('</script>')[0]
const fields={}
function element(){
  return {children:[],setAttribute(){},append(x){this.children.push(x)}}
}
const document={
  getElementById(id){return fields[id]??=element()},
  createElement:element
}
class Worker {
  constructor(url){
    const self={postMessage:data=>this.onmessage({data})}
    this.ready=resolveObjectURL(url).text().then(src=>{
      vm.runInNewContext(src,{self,atob})
      return self
    })
  }
  async postMessage(data){
    const self=await this.ready
    self.onmessage({data})
  }
}
async function test(){
  const ui=vm.createContext({document,Worker:process.argv.includes('--no-worker')?undefined:Worker,URL,Blob,atob})
  fields.sims={value:'16'}
  fields.side={value:'0'}
  await vm.runInContext(script,ui)
  const cells=fields.board.children
  assert.equal(cells.length,361)
  assert.equal(fields.ply.textContent,'0 手')
  await cells[180].onclick()
  assert.equal(cells[180].className,'B')
  assert.equal(fields.ply.textContent,'2 手')
  await fields.undo.onclick()
  assert.equal(fields.ply.textContent,'0 手')
  await fields.pass.onclick()
  assert.equal(fields.status.textContent,'白棋胜')
  fields.side.value='1'
  await fields.reset.onclick()
  assert.equal(fields.ply.textContent,'1 手')
  assert.equal(cells.filter(c=>c.className==='B').length,1)
  const legal=cells.find(c=>!c.disabled)
  await legal.onclick()
  assert.equal(fields.ply.textContent,'3 手')
  await fields.undo.onclick()
  assert.equal(fields.ply.textContent,'1 手')
  console.log('黑白双方落子、悔棋、停手、终局与新局通过')
}
test().catch(e=>{console.error(e);process.exitCode=1})
