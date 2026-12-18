import json, torch, numpy as np, copy, time
from pathlib import Path
from torch import nn
from hybrid_net import HybridMNISTClassifier, ClassicalTwinCNN, CNNBackbone, assert_backbones_equal
from mnist_loader import get_mnist_loaders
from train_eval import train_one_epoch, evaluate, final_test_evaluation, set_seeds, param_summary, save_weights, plot_phase3, _mean_std, save_json

# regenerate phase 3 deterministically
device = torch.device('cpu')
seeds=[0,1,2]
epochs=12
n_train=500; n_val=100; n_test=200; batch_size=16; lr=0.002
runs={'hybrid':[],'twin':[]}
for seed in seeds:
    set_seeds(seed)
    loaders = get_mnist_loaders(digits=(0,1), n_train=n_train, n_val=n_val, n_test=n_test, batch_size=batch_size, seed=seed, quick=False)
    train_loader,val_loader,test_loader = loaders['train'],loaders['val'],loaders['test']
    data_config=loaders['config']
    set_seeds(seed)
    backbone = CNNBackbone(n_features=2)
    set_seeds(seed)
    hybrid = HybridMNISTClassifier(n_qubits=2, qnn_seed=seed, backbone=copy.deepcopy(backbone)).to(device)
    set_seeds(seed)
    twin = ClassicalTwinCNN(n_features=2, backbone=copy.deepcopy(backbone)).to(device)
    assert_backbones_equal(hybrid, twin)
    if seed==0:
        print('param_counts:', json.dumps({'hybrid':param_summary(hybrid),'twin':param_summary(twin)}))
    for model,name in [(hybrid,'hybrid'),(twin,'twin')]:
        set_seeds(seed)
        criterion=nn.CrossEntropyLoss()
        optimizer=torch.optim.Adam(model.parameters(), lr=lr)
        grad_name = 'qnn.weight' if hasattr(model,'qnn') else 'twin_hidden.weight'
        history={'train_loss':[],'train_accuracy':[],'val_loss':[],'val_accuracy':[],'epoch_seconds':[],'grad_norm_avg_per_epoch':[],'grad_norm_name':grad_name,'grad_check_first_batch':None}
        t0_total=time.perf_counter()
        for epoch in range(1,epochs+1):
            t0=time.perf_counter()
            tr=train_one_epoch(model,train_loader,criterion,optimizer,device,do_grad_check=(epoch==1))
            va=evaluate(model,val_loader,criterion,device)
            epoch_sec=time.perf_counter()-t0
            if epoch==1: history['grad_check_first_batch']=tr['grad_check']
            history['train_loss'].append(tr['loss']); history['train_accuracy'].append(tr['accuracy'])
            history['val_loss'].append(va['loss']); history['val_accuracy'].append(va['accuracy'])
            history['epoch_seconds'].append(epoch_sec); history['grad_norm_avg_per_epoch'].append(tr['grad_norm_avg'])
            print(f"[{name} seed={seed}] epoch={epoch:02d}/{epochs} train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} val_acc={va['accuracy']:.4f} grad_norm_avg({grad_name})={tr['grad_norm_avg']:.6f} time_s={epoch_sec:.2f}")
        test=final_test_evaluation(model,test_loader,criterion,device)
        wall=time.perf_counter()-t0_total
        print(f"[{name} seed={seed}] final_test loss={test['loss']:.4f} acc={test['accuracy']:.4f} wall_s={wall:.2f}")
        runs[name].append({'model':name,'seed':seed,'param_summary':param_summary(model),'history':history,'final_test':test,'wall_seconds':wall})
        save_weights(model, Path(f"results/weights/binary_{name}_seed{seed}.pt"))
        print(f"saved results/weights/binary_{name}_seed{seed}.pt")

summary={}
for name in ['hybrid','twin']:
    summary[name]={
        'final_test_accuracy': {'mean':float(np.mean([r['final_test']['accuracy'] for r in runs[name]])), 'std_sample_ddof1':float(np.std([r['final_test']['accuracy'] for r in runs[name]],ddof=1)), 'n':3, 'label':'n=3 seeds, sample std', 'values':[r['final_test']['accuracy'] for r in runs[name]]},
        'final_train_loss': {'mean':float(np.mean([r['history']['train_loss'][-1] for r in runs[name]])), 'std_sample_ddof1':float(np.std([r['history']['train_loss'][-1] for r in runs[name]],ddof=1)), 'n':3, 'label':'n=3 seeds, sample std', 'values':[r['history']['train_loss'][-1] for r in runs[name]]},
        'final_val_loss': {'mean':float(np.mean([r['history']['val_loss'][-1] for r in runs[name]])), 'std_sample_ddof1':float(np.std([r['history']['val_loss'][-1] for r in runs[name]],ddof=1)), 'n':3, 'label':'n=3 seeds, sample std', 'values':[r['history']['val_loss'][-1] for r in runs[name]]},
        'wall_seconds': {'mean':float(np.mean([r['wall_seconds'] for r in runs[name]])), 'std_sample_ddof1':float(np.std([r['wall_seconds'] for r in runs[name]],ddof=1)), 'n':3, 'label':'n=3 seeds, sample std', 'values':[r['wall_seconds'] for r in runs[name]]},
    }
# gradient norm summary
hybrid_runs=runs['hybrid']
m1=float(np.mean([r['history']['grad_norm_avg_per_epoch'][0] for r in hybrid_runs]))
m6=float(np.mean([r['history']['grad_norm_avg_per_epoch'][5] for r in hybrid_runs]))
m12=float(np.mean([r['history']['grad_norm_avg_per_epoch'][11] for r in hybrid_runs]))
all_vals=[(r['seed'],i+1,v) for r in hybrid_runs for i,v in enumerate(r['history']['grad_norm_avg_per_epoch'])]
min_seed,min_ep,min_val=min(all_vals,key=lambda x:x[2])
results={'phase':'phase3_classical_twin_gradient_audit','status':'deterministic_regen','config':{'seeds':seeds,'epochs':epochs,'n_train':400,'n_val':100,'n_test':200,'batch_size':batch_size,'lr':lr,'quick':False,'device':'cpu','note':'Deterministic regen: seeds set before each model construction; dedicated torch.Generator for DataLoader shuffle and quantum initial weights. Supersedes previous phase3_metrics.json.'},'runs':runs,'summary_mean_std_ddof1':summary,'gradient_norm_summary':{'hybrid_qnn_weight_grad_norm_avg_over_batches':{'epoch_1_mean_across_seeds':m1,'epoch_6_mean_across_seeds':m6,'epoch_12_mean_across_seeds':m12,'min_over_all_epochs_and_seeds':float(min_val),'min_location':{'seed':min_seed,'epoch':min_ep},'n_seeds':3,'label':'n=3 seeds, sample std where applicable'}}}
# mark old
old_path=Path('results/phase3_metrics.json')
if old_path.exists():
    old=json.loads(old_path.read_text(encoding='utf-8'))
    old['superseded_by']='results/phase3_metrics_deterministic.json'
    old['superseded_note']='Superseded by deterministic regen (seeds set before each model construction; dedicated RNG for quantum weights/DataLoader). Kept for record.'
    old_path.write_text(json.dumps(old,indent=2),encoding='utf-8')
    print('marked old phase3_metrics.json as superseded')
Path('results/phase3_metrics_deterministic.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
# also copy as main name
Path('results/phase3_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
plot_phase3(results, Path('results/phase3_deterministic'))
print('summary:', json.dumps(summary, indent=2))
print('grad_summary:', json.dumps(results['gradient_norm_summary'], indent=2))
