// SPDX-License-Identifier: AGPL-3.0-only
use rk_inkling_cpu::{Session, VOCAB};
use std::{env, ffi::CString, fs, time::Instant};

fn main() {
    let a: Vec<_> = env::args().collect();
    assert_eq!(a.len(), 5);
    let steps = a[4].parse::<usize>().unwrap();
    assert!((1..=192).contains(&steps));
    let file = CString::new(a[1].as_bytes()).unwrap();
    let mut model = unsafe { Session::open(&file, 4) }.unwrap();
    assert!(model.set_placement(true).is_err());
    model.set_expert_cache(256).unwrap();
    let init = Instant::now();
    model.set_placement(true).unwrap();
    println!("init {:?}", init.elapsed());
    for (p, prefix) in a[2..4].iter().enumerate() {
        let input = fs::read(format!("{prefix}.i32")).unwrap();
        assert_eq!(input.len(), 512);
        let ids: Vec<_> = input.chunks_exact(4).map(|t| i32::from_le_bytes(t.try_into().unwrap())).collect();
        let data = fs::read(format!("{prefix}.bin")).unwrap();
        assert!(data.len() >= (steps+1)*VOCAB*4);
        let order = if p==0 { "WCHHC" } else { "WHCCH" };
        for mode in order.chars() {
            model.reset();
            let use_gpu = mode!='C';
            model.set_placement(use_gpu).unwrap();
            let before = model.placement_counts();
            let start = Instant::now();
            let (mut output, times) = model.logits(&ids).unwrap();
            let pre = start.elapsed().as_secs_f64()*1000.;
            let after = model.placement_counts();
            let delta: Vec<_> = after.iter().zip(before).map(|(x,y)| x-y).collect();
            if !use_gpu {
                assert_eq!(before,after);
            } else {
                assert!(delta[0]>0 && delta[2]>0 && delta[3]>=32*delta[2]);
            }
            assert!(model.set_placement(false).is_err());
            let mut decode=0.;
            for pos in 0..=steps {
                let mut next=0;
                for (i,&v) in output.iter().enumerate() {
                    let k=(pos*VOCAB+i)*4;
                    assert_eq!(v.to_bits(),u32::from_le_bytes(data[k..k+4].try_into().unwrap()),"position {pos} logit {i}");
                    if v>output[next] { next=i; }
                }
                if pos<steps {
                    let now=Instant::now();
                    output=model.logits(&[next as i32]).unwrap().0;
                    decode+=now.elapsed().as_secs_f64()*1000.;
                }
            }
            assert_eq!(after,model.placement_counts());
            println!("exact {p} {mode} {pre:.4} {decode:.4} {:.4} {} {} {} {} {}",times[2]*1000.,delta[0],delta[1],delta[2],delta[3],delta[4]);
        }
    }
    model.reset();
    model.set_expert_cache(0).unwrap();
    assert_eq!(model.placement_counts(),[0;5]);
}
