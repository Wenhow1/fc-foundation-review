from train_c import *
arm,device,out=sys.argv[1:]; torch.set_num_threads(1)
if device=='cuda':
    e.configure()
    torch.cuda.set_per_process_memory_fraction(5000*2**20/torch.cuda.get_device_properties(0).total_memory)
c=config('C0');m=build(c,arm).to(device);o=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
base=build(c,'F0c').to(device).eval()
rows=[r for r in e.read(e.DATA/'index.private.json') if r['split']=='train'];don=donors(rows);seen=set();losses=[]
for pos,i in enumerate(torch.randperm(len(rows),generator=torch.Generator().manual_seed(12)).tolist()[:16],1):
    r=rows[i];own=views(r,seen);src=views(rows[don[i]],seen) if arm=='F1GRc' else own
    o.zero_grad(set_to_none=True);o.param_groups[0]['lr']=learning_rate(pos,c['lr'],1668,41130,True)
    ls=[]
    for cell,(x,_) in own.items():
        g,ix=make(cell,own,src,quadrant(r['dataset'],r['id'],1),'F0' if arm=='F0c' else 'F1')
        g=g.to(device);ix=ix.to(device);y=m(g,ix)
        if pos==1 and arm in ('F1Gc','F1GRc'):
            assert torch.equal(y.detach(),base.train()(g,ix).detach()) and gate_value(m)==0
        loss=(y-torch.from_numpy(x[tuple(ix.cpu())]).to(device)).square().mean()
        (loss/len(own)).backward();ls.append(loss.item())
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();losses.append(float(np.mean(ls)))
if arm in ('F1Gc','F1GRc'):assert gate_value(m)!=0
e.dump(Path(out),dict(losses=losses,gate_after=gate_value(m),steps=len(losses)))
