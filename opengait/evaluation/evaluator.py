import os
from time import strftime, localtime
import numpy as np
from utils import get_msg_mgr, mkdir

from .metric import mean_iou, cuda_dist, compute_ACC_mAP, evaluate_rank, evaluate_many
from .re_rank import re_ranking
from . import openset

def de_diag(acc, each_angle=False):
    # Exclude identical-view cases
    dividend = acc.shape[1] - 1.
    result = np.sum(acc - np.diag(np.diag(acc)), 1) / dividend
    if not each_angle:
        result = np.mean(result)
    return result


def cross_view_gallery_evaluation(feature, label, seq_type, view, dataset, metric):
    '''More details can be found: More details can be found in 
        [A Comprehensive Study on the Evaluation of Silhouette-based Gait Recognition](https://ieeexplore.ieee.org/document/9928336).
    '''
    probe_seq_dict = {'CASIA-B': {'NM': ['nm-01'], 'BG': ['bg-01'], 'CL': ['cl-01']},
                      'OUMVLP': {'NM': ['00']}}

    gallery_seq_dict = {'CASIA-B': ['nm-02', 'bg-02', 'cl-02'],
                        'OUMVLP': ['01']}

    msg_mgr = get_msg_mgr()
    acc = {}
    mean_ap = {}
    view_list = sorted(np.unique(view))
    for (type_, probe_seq) in probe_seq_dict[dataset].items():
        acc[type_] = np.zeros(len(view_list)) - 1.
        mean_ap[type_] = np.zeros(len(view_list)) - 1.
        for (v1, probe_view) in enumerate(view_list):
            pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
                view, probe_view)
            probe_x = feature[pseq_mask, :]
            probe_y = label[pseq_mask]
            gseq_mask = np.isin(seq_type, gallery_seq_dict[dataset])
            gallery_y = label[gseq_mask]
            gallery_x = feature[gseq_mask, :]
            dist = cuda_dist(probe_x, gallery_x, metric)
            eval_results = compute_ACC_mAP(
                dist.cpu().numpy(), probe_y, gallery_y, view[pseq_mask], view[gseq_mask])
            acc[type_][v1] = np.round(eval_results[0] * 100, 2)
            mean_ap[type_][v1] = np.round(eval_results[1] * 100, 2)

    result_dict = {}
    msg_mgr.log_info(
        '===Cross View Gallery Evaluation (Excluded identical-view cases)===')
    out_acc_str = "========= Rank@1 Acc =========\n"
    out_map_str = "============= mAP ============\n"
    for type_ in probe_seq_dict[dataset].keys():
        avg_acc = np.mean(acc[type_])
        avg_map = np.mean(mean_ap[type_])
        result_dict[f'scalar/test_accuracy/{type_}-Rank@1'] = avg_acc
        result_dict[f'scalar/test_accuracy/{type_}-mAP'] = avg_map
        out_acc_str += f"{type_}:\t{acc[type_]}, mean: {avg_acc:.2f}%\n"
        out_map_str += f"{type_}:\t{mean_ap[type_]}, mean: {avg_map:.2f}%\n"
    # msg_mgr.log_info(f'========= Rank@1 Acc =========')
    msg_mgr.log_info(f'{out_acc_str}')
    # msg_mgr.log_info(f'========= mAP =========')
    msg_mgr.log_info(f'{out_map_str}')
    return result_dict

# Modified From https://github.com/AbnerHqC/GaitSet/blob/master/model/utils/evaluator.py


def single_view_gallery_evaluation(feature, label, seq_type, view, dataset, metric):
    probe_seq_dict = {'CASIA-B': {'NM': ['nm-05', 'nm-06'], 'BG': ['bg-01', 'bg-02'], 'CL': ['cl-01', 'cl-02']},
                      'OUMVLP': {'NM': ['00']},
                      'CASIA-E': {'NM': ['H-scene2-nm-1', 'H-scene2-nm-2', 'L-scene2-nm-1', 'L-scene2-nm-2', 'H-scene3-nm-1', 'H-scene3-nm-2', 'L-scene3-nm-1', 'L-scene3-nm-2', 'H-scene3_s-nm-1', 'H-scene3_s-nm-2', 'L-scene3_s-nm-1', 'L-scene3_s-nm-2', ],
                                  'BG': ['H-scene2-bg-1', 'H-scene2-bg-2', 'L-scene2-bg-1', 'L-scene2-bg-2', 'H-scene3-bg-1', 'H-scene3-bg-2', 'L-scene3-bg-1', 'L-scene3-bg-2', 'H-scene3_s-bg-1', 'H-scene3_s-bg-2', 'L-scene3_s-bg-1', 'L-scene3_s-bg-2'],
                                  'CL': ['H-scene2-cl-1', 'H-scene2-cl-2', 'L-scene2-cl-1', 'L-scene2-cl-2', 'H-scene3-cl-1', 'H-scene3-cl-2', 'L-scene3-cl-1', 'L-scene3-cl-2', 'H-scene3_s-cl-1', 'H-scene3_s-cl-2', 'L-scene3_s-cl-1', 'L-scene3_s-cl-2']
                                  },
                      'SUSTech1K': {'Normal': ['01-nm'], 'Bag': ['bg'], 'Clothing': ['cl'], 'Carrying':['cr'], 'Umberalla': ['ub'], 'Uniform': ['uf'], 'Occlusion': ['oc'],'Night': ['nt'], 'Overall': ['01','02','03','04']}
                      }
    gallery_seq_dict = {'CASIA-B': ['nm-01', 'nm-02', 'nm-03', 'nm-04'],
                        'OUMVLP': ['01'],
                        'CASIA-E': ['H-scene1-nm-1', 'H-scene1-nm-2', 'L-scene1-nm-1', 'L-scene1-nm-2'],
                        'SUSTech1K': ['00-nm'],}
    msg_mgr = get_msg_mgr()
    acc = {}
    view_list = sorted(np.unique(view))
    num_rank = 1
    if dataset == 'CASIA-E':
        view_list.remove("270")
    if dataset == 'SUSTech1K':
        num_rank = 5 
    view_num = len(view_list)

    for (type_, probe_seq) in probe_seq_dict[dataset].items():
        acc[type_] = np.zeros((view_num, view_num, num_rank)) - 1.
        for (v1, probe_view) in enumerate(view_list):
            pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
                view, probe_view)
            pseq_mask = pseq_mask if 'SUSTech1K' not in dataset   else np.any(np.asarray(
                        [np.char.find(seq_type, probe)>=0 for probe in probe_seq]), axis=0
                            ) & np.isin(view, probe_view) # For SUSTech1K only
            probe_x = feature[pseq_mask, :]
            probe_y = label[pseq_mask]

            for (v2, gallery_view) in enumerate(view_list):
                gseq_mask = np.isin(seq_type, gallery_seq_dict[dataset]) & np.isin(
                    view, [gallery_view])
                gseq_mask = gseq_mask if 'SUSTech1K' not in dataset  else np.any(np.asarray(
                            [np.char.find(seq_type, gallery)>=0 for gallery in gallery_seq_dict[dataset]]), axis=0
                                ) & np.isin(view, [gallery_view]) # For SUSTech1K only
                gallery_y = label[gseq_mask]
                gallery_x = feature[gseq_mask, :]
                dist = cuda_dist(probe_x, gallery_x, metric)
                idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()
                acc[type_][v1, v2, :] = np.round(np.sum(np.cumsum(np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]], 1) > 0,
                                                     0) * 100 / dist.shape[0], 2)

    result_dict = {}
    msg_mgr.log_info('===Rank-1 (Exclude identical-view cases)===')
    out_str = ""
    for rank in range(num_rank):
        out_str = ""
        for type_ in probe_seq_dict[dataset].keys():
            sub_acc = de_diag(acc[type_][:,:,rank], each_angle=True)
            if rank == 0:
                msg_mgr.log_info(f'{type_}@R{rank+1}: {sub_acc}')
                result_dict[f'scalar/test_accuracy/{type_}@R{rank+1}'] = np.mean(sub_acc)
            out_str += f"{type_}@R{rank+1}: {np.mean(sub_acc):.2f}%\t"
        msg_mgr.log_info(out_str)
    if dataset == 'CASIA-B':
        try:
            from sklearn.metrics import roc_curve
            import os, pickle
            unique_test_ids = np.unique(label)
            num_intruders = 5  # 10% of 50 in CASIA-B test set
            gallery_allowed_ids = unique_test_ids[:-num_intruders]

            probe_mask_nm = np.isin(seq_type, ['nm-05', 'nm-06'])
            gallery_mask_nm = np.isin(seq_type, ['nm-01', 'nm-02', 'nm-03', 'nm-04'])

            probe_features = feature[probe_mask_nm, :]
            probe_lbls = label[probe_mask_nm]
            
            gallery_features = feature[gallery_mask_nm, :]
            gallery_lbls = label[gallery_mask_nm]

            g_allowed_mask = np.isin(gallery_lbls, gallery_allowed_ids)
            gallery_features_os = gallery_features[g_allowed_mask]
            gallery_lbls_os = gallery_lbls[g_allowed_mask]

            dist_os = cuda_dist(probe_features, gallery_features_os, metric).cpu().numpy()

            is_known = np.isin(probe_lbls, gallery_allowed_ids)

            y_true_matrix = (np.reshape(probe_lbls, [-1, 1]) == np.reshape(gallery_lbls_os, [1, -1]))
            dist_genuine = dist_os.copy()
            dist_genuine[~y_true_matrix] = np.inf
            min_dists_known_same = dist_genuine[is_known].min(axis=1)

            min_dists = dist_os.min(axis=1)
            min_dists_intruder = min_dists[~is_known]

            y_true = y_true_matrix.flatten()
            y_score = -dist_os.flatten()
            fpr, tpr, thresholds = roc_curve(y_true, y_score)
            
            fnr = 1 - tpr
            eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
            eer = fpr[eer_idx]
            
            msg_mgr.log_info('===Verification===')
            msg_mgr.log_info(f"CASIA-B NM - EER: {eer*100:.2f}%")

            os.makedirs("roc_data", exist_ok=True)
            with open("roc_data/roc_curve_data_casiab.pkl", "wb") as f:
                pickle.dump({'FPR': fpr, 'TPR': tpr, 'Thresholds': thresholds, 'EER': eer,
                             'MinDists_Known_Same': min_dists_known_same, 
                             'MinDists_Intruder': min_dists_intruder,
                             'probe_features': probe_features,
                             'gallery_features': gallery_features_os,
                             'probe_lbls': probe_lbls,
                             'gallery_lbls': gallery_lbls_os}, f)
            msg_mgr.log_info("Verification data for CASIA-B saved to roc_curve_data_casiab.pkl")
        except Exception as e:
            msg_mgr.log_info(f"Failed to save CASIA-B ROC data: {e}")

    return result_dict


def evaluate_indoor_dataset(data, dataset, metric='euc', cross_view_gallery=False):
    feature, label, seq_type, view = data['embeddings'], data['labels'], data['types'], data['views']
    label = np.array(label)
    view = np.array(view)

    if dataset not in ('CASIA-B', 'OUMVLP', 'CASIA-E', 'SUSTech1K'):
        raise KeyError("DataSet %s hasn't been supported !" % dataset)
    if True:
        try:
            import os, pickle
            os.makedirs("roc_data", exist_ok=True)
            file_name = f"roc_data/{dataset.lower()}_all_embeddings.pkl"
            with open(file_name, "wb") as f:
                pickle.dump({
                    'features': feature,
                    'lbls': label,
                    'types': seq_type,
                    'views': view
                }, f)
        except Exception as e:
            get_msg_mgr().log_info(f"Failed to save embeddings for {dataset}: {e}")

    if cross_view_gallery:
        return cross_view_gallery_evaluation(
            feature, label, seq_type, view, dataset, metric)
    else:
        return single_view_gallery_evaluation(
            feature, label, seq_type, view, dataset, metric)


# open-set probe sets: condition -> (type substrings to include, type substrings to exclude)
SUSTECH1K_PROBES = {'Normal': (['01-nm'], []), 'Bag': (['bg'], []), 'Clothing': (['cl'], []), 'Carrying': (['cr'], []),
                    'Umbrella': (['ub'], []), 'Uniform': (['uf'], []), 'Occlusion': (['oc'], []), 'Night': (['nt'], []),
                    'Overall': (['01', '02', '03', '04'], []),
                    # every probe but the night ones (any type with 'nt', e.g. 01-cr-nt): the 58 night subjects give the
                    # non-mated probes closest to the gallery and set the FPIR threshold of every condition they enter
                    'OverallNoNight': (['01', '02', '03', '04'], ['nt'])}


def evaluate_SUSTech1K(data, dataset, metric='euc', save_name=None, openset_cfg=None):
    """SUSTech1K: official closed-set Rank-1 + open-set protocol per probe condition.

    Closed set: single_view_gallery_evaluation unchanged (00-nm gallery, per view pair, identical views excluded).
    Open set (openset.SU2024_CFG, as Gait3D): one mean template per subject over all its 00-nm sequences (every view);
    the same 50 fixed sets of 21.5 % non-mated subjects (openset.SU2024_SPLITS['SUSTech1K']) are removed from the
    gallery for every condition; the probes of each condition (same substring match as the official protocol,
    every view) are scored separately, plus 'Overall' (every 01-04 probe) and 'OverallNoNight' (Overall without the
    '*nt*' probes, same gallery). Result keys su2024[_cos]_<condition>.
    """
    msg_mgr = get_msg_mgr()
    results = evaluate_indoor_dataset(data, dataset, metric)  # official closed-set Rank-1

    os_cfg = {**openset.DEFAULT_CFG, 'su2024_similarity': ['euc'], **(openset_cfg or {})}
    features = np.asarray(data['embeddings'], np.float32)
    labels, types = np.asarray(data['labels']), np.asarray(data['types'])
    gallery_mask = np.char.find(types, '00-nm') >= 0
    su_sets = openset.load_su2024_splits(dataset, os_cfg['su2024_splits'])
    msg_mgr.log_info(f'===Open-set (SUSTech1K)=== gallery 00-nm: {gallery_mask.sum()} sequences, '
                     f'{len(np.unique(labels[gallery_mask]))} subjects; non-mated sets: '
                     + (f'{len(su_sets)} fixed' if su_sets is not None else 'random'))
    dist_fn = lambda x, y, m: cuda_dist(np.asarray(x, np.float32), np.asarray(y, np.float32), m).cpu().numpy()
    os_results = {}
    for cond, (keys, excluded) in SUSTECH1K_PROBES.items():
        probe_mask = np.any([np.char.find(types, k) >= 0 for k in keys], axis=0) & ~gallery_mask
        for k in excluded:
            probe_mask &= np.char.find(types, k) < 0
        for sim in os_cfg['su2024_similarity']:
            res = openset.run_su2024(features[probe_mask], features[gallery_mask], labels[probe_mask],
                                     labels[gallery_mask], dist_fn, similarity=sim, localscore_k=0,
                                     cfg={'unknown_sets': su_sets})
            os_results.update({f'{name}_{cond}': r for name, r in res.items()})
        msg_mgr.log_info(f'{cond}: {probe_mask.sum()} probes, {len(np.unique(labels[probe_mask]))} subjects')
    for line in openset.format_summary(os_results):
        msg_mgr.log_info(line)
    results.update(openset.to_scalars(os_results))
    path = openset.save_results(os_results, dataset, save_name or 'model', os_cfg['output_dir'], metric=metric,
                                features=features, labels=labels, types=types, views=np.asarray(data['views']))
    msg_mgr.log_info(f'Open-set results saved to {os.path.abspath(path)}')
    return results


def evaluate_real_scene(data, dataset, metric='euc'):
    msg_mgr = get_msg_mgr()
    feature, label, seq_type = data['embeddings'], data['labels'], data['types']
    label = np.array(label)

    gallery_seq_type = {'0001-1000': ['1', '2'],
                        "HID2021": ['0'], '0001-1000-test': ['0'],
                        'GREW': ['01'], 'TTG-200': ['1']}
    probe_seq_type = {'0001-1000': ['3', '4', '5', '6'],
                      "HID2021": ['1'], '0001-1000-test': ['1'],
                      'GREW': ['02'], 'TTG-200': ['2', '3', '4', '5', '6']}

    num_rank = 20
    acc = np.zeros([num_rank]) - 1.
    gseq_mask = np.isin(seq_type, gallery_seq_type[dataset])
    gallery_x = feature[gseq_mask, :]
    gallery_y = label[gseq_mask]
    pseq_mask = np.isin(seq_type, probe_seq_type[dataset])
    probe_x = feature[pseq_mask, :]
    probe_y = label[pseq_mask]

    dist = cuda_dist(probe_x, gallery_x, metric)
    idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()
    acc = np.round(np.sum(np.cumsum(np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]], 1) > 0,
                          0) * 100 / dist.shape[0], 2)
    msg_mgr.log_info('==Rank-1==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[0])))
    msg_mgr.log_info('==Rank-5==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[4])))
    msg_mgr.log_info('==Rank-10==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[9])))
    msg_mgr.log_info('==Rank-20==')
    msg_mgr.log_info('%.3f' % (np.mean(acc[19])))
    return {"scalar/test_accuracy/Rank-1": np.mean(acc[0]), "scalar/test_accuracy/Rank-5": np.mean(acc[4])}


def GREW_submission(data, dataset, metric='euc'):
    get_msg_mgr().log_info("Evaluating GREW")
    feature, label, seq_type, view = data['embeddings'], data['labels'], data['types'], data['views']
    label = np.array(label)
    view = np.array(view)
    gallery_seq_type = {'GREW': ['01', '02']}
    probe_seq_type = {'GREW': ['03']}
    gseq_mask = np.isin(seq_type, gallery_seq_type[dataset])
    gallery_x = feature[gseq_mask, :]
    gallery_y = label[gseq_mask]
    pseq_mask = np.isin(seq_type, probe_seq_type[dataset])
    probe_x = feature[pseq_mask, :]
    probe_y = view[pseq_mask]

    num_rank = 20
    dist = cuda_dist(probe_x, gallery_x, metric)
    idx = dist.topk(num_rank, largest=False)[1].cpu().numpy()

    save_path = os.path.join(
        "GREW_result/"+strftime('%Y-%m%d-%H%M%S', localtime())+".csv")
    mkdir("GREW_result")
    with open(save_path, "w") as f:
        f.write("videoId,rank1,rank2,rank3,rank4,rank5,rank6,rank7,rank8,rank9,rank10,rank11,rank12,rank13,rank14,rank15,rank16,rank17,rank18,rank19,rank20\n")
        for i in range(len(idx)):
            r_format = [int(idx) for idx in gallery_y[idx[i, 0:num_rank]]]
            output_row = '{}'+',{}'*num_rank+'\n'
            f.write(output_row.format(probe_y[i], *r_format))
        print("GREW result saved to {}/{}".format(os.getcwd(), save_path))
        
    import pickle
    with open('embeddings_grew_gallery_deepgaitv2.pkl', 'wb') as f:
        pickle.dump({'embeddings': gallery_x, 'labels': gallery_y}, f)
    with open('embeddings_grew_probe_deepgaitv2.pkl', 'wb') as f:
        pickle.dump({'embeddings': probe_x, 'labels': probe_y}, f)
    print("Saved GREW embeddings to embeddings_grew_gallery_deepgaitv2.pkl and embeddings_grew_probe_deepgaitv2.pkl")
    return


def HID_submission(data, dataset, rerank=True, metric='euc'):
    msg_mgr = get_msg_mgr()
    msg_mgr.log_info("Evaluating HID")
    feature, label, seq_type = data['embeddings'], data['labels'], data['views']
    label = np.array(label)
    seq_type = np.array(seq_type)
    probe_mask = (label == "probe")
    gallery_mask = (label != "probe")
    gallery_x = feature[gallery_mask, :]
    gallery_y = label[gallery_mask]
    probe_x = feature[probe_mask, :]
    probe_y = seq_type[probe_mask]
    if rerank:
        feat = np.concatenate([probe_x, gallery_x])
        dist = cuda_dist(feat, feat, metric).cpu().numpy()
        msg_mgr.log_info("Starting Re-ranking")
        re_rank = re_ranking(
            dist, probe_x.shape[0], k1=6, k2=6, lambda_value=0.3)
        idx = np.argsort(re_rank, axis=1)
    else:
        dist = cuda_dist(probe_x, gallery_x, metric)
        idx = dist.cpu().sort(1)[1].numpy()

    save_path = os.path.join(
        "HID_result/"+strftime('%Y-%m%d-%H%M%S', localtime())+".csv")
    mkdir("HID_result")
    with open(save_path, "w") as f:
        f.write("videoID,label\n")
        for i in range(len(idx)):
            f.write("{},{}\n".format(probe_y[i], gallery_y[idx[i, 0]]))
        print("HID result saved to {}/{}".format(os.getcwd(), save_path))
    return


def evaluate_segmentation(data, dataset):
    labels = data['mask']
    pred = data['pred']
    miou = mean_iou(pred, labels)
    get_msg_mgr().log_info('mIOU: %.3f' % (miou.mean()))
    return {"scalar/test_accuracy/mIOU": miou}

def evaluate_OUMVLP(data, dataset, metric='euc', save_name=None, openset_cfg=None):
    """OU-MVLP: official closed-set Rank-1 + open-set protocol (openset.SU2024_CFG, as SUSTech1K / Gait3D).

    Closed set: single_view_gallery_evaluation unchanged (probe seq '00' vs gallery seq '01', per view pair).
    Open set: one mean template per subject over all its '01' sequences (every view); probes are every '00'
    sequence (every view) of the subjects that have a template; the 50 fixed sets of 21.5 % non-mated subjects
    (openset.SU2024_SPLITS['OUMVLP']) are drawn from the test subjects with both probe and gallery sequences.
    Test subjects with probes but no gallery (23 in the released data) are left out of the open set, as they
    would be non-mated in every split. Result key su2024 (same pkl layout as Gait3D, usable by score_norm.py).
    """
    msg_mgr = get_msg_mgr()
    results = evaluate_indoor_dataset(data, dataset, metric)  # official closed-set Rank-1

    os_cfg = {**openset.DEFAULT_CFG, 'su2024_similarity': ['euc'], **(openset_cfg or {})}
    features = np.asarray(data['embeddings'], np.float32)
    labels, types = np.asarray(data['labels']), np.asarray(data['types'])
    gallery_mask = types == '01'
    probe_mask = (types == '00') & np.isin(labels, labels[gallery_mask])
    msg_mgr.log_info(f'===Open-set (OUMVLP)=== gallery 01: {gallery_mask.sum()} sequences, '
                     f'{len(np.unique(labels[gallery_mask]))} subjects; probes 00: {probe_mask.sum()} sequences, '
                     f'{len(np.unique(labels[probe_mask]))} subjects ({((types == "00") & ~probe_mask).sum()} probes '
                     f'without gallery left out)')
    su_sets = openset.load_su2024_splits(dataset, os_cfg['su2024_splits'])
    msg_mgr.log_info('su2024 non-mated sets: ' + (f'{len(su_sets)} fixed' if su_sets is not None else 'random'))
    dist_fn = lambda x, y, m: cuda_dist(np.asarray(x, np.float32), np.asarray(y, np.float32), m).cpu().numpy()
    os_results = {}
    for sim in os_cfg['su2024_similarity']:
        os_results.update(openset.run_su2024(features[probe_mask], features[gallery_mask], labels[probe_mask],
                                             labels[gallery_mask], dist_fn, similarity=sim, localscore_k=0,
                                             cfg={'unknown_sets': su_sets}))
    for line in openset.format_summary(os_results):
        msg_mgr.log_info(line)
    results.update(openset.to_scalars(os_results))
    path = openset.save_results(os_results, dataset, save_name or 'model', os_cfg['output_dir'], metric=metric,
                                probe_features=features[probe_mask], gallery_features=features[gallery_mask],
                                probe_lbls=labels[probe_mask], gallery_lbls=labels[gallery_mask],
                                probe_views=np.asarray(data['views'])[probe_mask])
    msg_mgr.log_info(f'Open-set results saved to {os.path.abspath(path)}')
    return results


# CASIA-B open-set probe conditions (same probe lists as single_view_gallery_evaluation), gallery nm-01..04
CASIAB_PROBES = {'NM': ['nm-05', 'nm-06'], 'BG': ['bg-01', 'bg-02'], 'CL': ['cl-01', 'cl-02'],
                 'All': ['nm-05', 'nm-06', 'bg-01', 'bg-02', 'cl-01', 'cl-02']}
CASIAB_GALLERY = ['nm-01', 'nm-02', 'nm-03', 'nm-04']


def evaluate_CASIAB(data, dataset, metric='euc', save_name=None, openset_cfg=None):
    """CASIA-B: official closed-set Rank-1 per condition + open-set protocol (openset.SU2024_CFG, as SUSTech1K).

    Closed set: single_view_gallery_evaluation unchanged (gallery nm-01..04, probes nm-05/06, bg-01/02, cl-01/02,
    per view pair, identical views excluded). Open set: one mean template per subject over all its nm-01..04
    sequences (every view); the same 50 fixed sets of 21.5 % non-mated subjects (openset.SU2024_SPLITS['CASIA-B'])
    are removed from the gallery for every condition; the probes of each condition (every view) are scored
    separately, plus 'All' (every probe, shared threshold). Result keys su2024_<condition>.
    """
    msg_mgr = get_msg_mgr()
    results = evaluate_indoor_dataset(data, dataset, metric)  # official closed-set Rank-1

    os_cfg = {**openset.DEFAULT_CFG, 'su2024_similarity': ['euc'], **(openset_cfg or {})}
    features = np.asarray(data['embeddings'], np.float32)
    labels, types = np.asarray(data['labels']), np.asarray(data['types'])
    gallery_mask = np.isin(types, CASIAB_GALLERY)
    su_sets = openset.load_su2024_splits(dataset, os_cfg['su2024_splits'])
    msg_mgr.log_info(f'===Open-set (CASIA-B)=== gallery nm-01..04: {gallery_mask.sum()} sequences, '
                     f'{len(np.unique(labels[gallery_mask]))} subjects; non-mated sets: '
                     + (f'{len(su_sets)} fixed' if su_sets is not None else 'random'))
    dist_fn = lambda x, y, m: cuda_dist(np.asarray(x, np.float32), np.asarray(y, np.float32), m).cpu().numpy()
    os_results = {}
    for cond, probe_types in CASIAB_PROBES.items():
        probe_mask = np.isin(types, probe_types)
        for sim in os_cfg['su2024_similarity']:
            res = openset.run_su2024(features[probe_mask], features[gallery_mask], labels[probe_mask],
                                     labels[gallery_mask], dist_fn, similarity=sim, localscore_k=0,
                                     cfg={'unknown_sets': su_sets})
            os_results.update({f'{name}_{cond}': r for name, r in res.items()})
        msg_mgr.log_info(f'{cond}: {probe_mask.sum()} probes, {len(np.unique(labels[probe_mask]))} subjects')
    for line in openset.format_summary(os_results):
        msg_mgr.log_info(line)
    results.update(openset.to_scalars(os_results))
    path = openset.save_results(os_results, dataset, save_name or 'model', os_cfg['output_dir'], metric=metric,
                                features=features, labels=labels, types=types, views=np.asarray(data['views']))
    msg_mgr.log_info(f'Open-set results saved to {os.path.abspath(path)}')
    return results


def evaluate_Gait3D(data, dataset, metric='euc', save_name=None, openset_cfg=None):
    msg_mgr = get_msg_mgr()

    features, labels, cams, time_seqs = data['embeddings'], data['labels'], data['types'], data['views']
    import json
    probe_sets = json.load(
        open('./datasets/Gait3D/Gait3D.json', 'rb'))['PROBE_SET']
    probe_mask = []
    for id, ty, sq in zip(labels, cams, time_seqs):
        if '-'.join([id, ty, sq]) in probe_sets:
            probe_mask.append(True)
        else:
            probe_mask.append(False)
    probe_mask = np.array(probe_mask)

    # probe_features = features[:probe_num]
    probe_features = features[probe_mask]
    # gallery_features = features[probe_num:]
    gallery_features = features[~probe_mask]
    
    probe_lbls = np.asarray(labels)[probe_mask]
    gallery_lbls = np.asarray(labels)[~probe_mask]

    return closed_and_openset(probe_features, gallery_features, probe_lbls, gallery_lbls,
                              dataset, metric, save_name, openset_cfg)


def evaluate_GREW(data, dataset, metric='euc', save_name=None, openset_cfg=None):
    """Local GREW evaluation (the official probe set is only scored by the remote server).

    Each test ID has one sequence of type '01' and one of type '02' (both official gallery):
    '01' is used as gallery and '02' as probe. The unlabelled official probe set is ignored.
    """
    msg_mgr = get_msg_mgr()
    features, labels, types = data['embeddings'], np.asarray(data['labels']), np.asarray(data['types'])
    gallery_mask = (types == '01') & (labels != 'probe')
    probe_mask = (types == '02') & (labels != 'probe')
    msg_mgr.log_info(f"GREW local split: {probe_mask.sum()} probes ('02') vs {gallery_mask.sum()} gallery ('01')")

    # legacy10 is specific to the old Gait3D evaluation
    openset_cfg = {'legacy_split': False, **(openset_cfg or {})}
    return closed_and_openset(features[probe_mask], features[gallery_mask], labels[probe_mask],
                              labels[gallery_mask], dataset, metric, save_name, openset_cfg)


def closed_and_openset(probe_features, gallery_features, probe_lbls, gallery_lbls,
                       dataset, metric, save_name, openset_cfg):
    """Closed-set CMC/mAP on the full gallery + open-set protocol on the same distance matrix."""
    msg_mgr = get_msg_mgr()
    results = {}
    msg_mgr.log_info(f"The test metric you choose is {metric}.")

    # CALCULAMOS RANK 1 CON LOS DATOS COMPLETOS
    dist_full = cuda_dist(probe_features, gallery_features, metric).cpu().numpy()
    cmc, all_AP, all_INP = evaluate_rank(dist_full, probe_lbls, gallery_lbls)

    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    for r in [1, 5, 10]:
        results['scalar/test_accuracy/Rank-{}'.format(r)] = cmc[r - 1] * 100
    results['scalar/test_accuracy/mAP'] = mAP * 100
    results['scalar/test_accuracy/mINP'] = mINP * 100
    
    # Open-set protocol (opengait/evaluation/openset.py), reusing the full distance matrix
    os_cfg = {**openset.DEFAULT_CFG, **(openset_cfg or {})}
    os_results = openset.run_protocol(dist_full, probe_lbls, gallery_lbls, os_cfg)
    if os_cfg['su2024']:
        # embeddings may be float16 (enable_float16) while templates are float32
        dist_fn = lambda x, y, m: cuda_dist(np.asarray(x, np.float32), np.asarray(y, np.float32), m).cpu().numpy()
        su_sets = openset.load_su2024_splits(dataset, os_cfg['su2024_splits'])
        msg_mgr.log_info('su2024 non-mated sets: ' + (f'{len(su_sets)} fixed ({os_cfg["su2024_splits"]})'
                                                      if su_sets is not None else 'random'))
        for sim in os_cfg['su2024_similarity']:
            for k in os_cfg['su2024_localscore_k']:
                os_results.update(openset.run_su2024(
                    probe_features, gallery_features, probe_lbls, gallery_lbls, dist_fn,
                    similarity=sim, localscore_k=k, cfg={'unknown_sets': su_sets}))
    msg_mgr.log_info('===Open-set===')
    for line in openset.format_summary(os_results):
        msg_mgr.log_info(line)
    results.update(openset.to_scalars(os_results))

    path = openset.save_results(
        os_results, dataset, save_name or 'model', os_cfg['output_dir'], metric=metric,
        probe_features=probe_features, gallery_features=gallery_features,
        probe_lbls=probe_lbls, gallery_lbls=gallery_lbls)
    msg_mgr.log_info(f"Open-set results saved to {os.path.abspath(path)}")

    # print_csv_format(dataset_name, results)
    msg_mgr.log_info(results)
    return results



# CCPG official conditions: probe types and gallery types (same lists as probe_seq_dict / gallery_seq_dict below)
CCPG_CONDITIONS = {'CL': (["U0_D0_BG", "U0_D0"], ["U1_D1", "U2_D2", "U3_D3"]),
                   'UP': (["U3_D3"], ["U0_D3"]),
                   'DN': (["U1_D0"], ["U1_D1"]),
                   'BG': (["U0_D0_BG"], ["U0_D0"])}


# Distance given to a subject without gallery in a condition (UP: one test subject has no U0_D3 sequence) in the pooled
# 'All' matrix: finite, so that the verification ROC accepts it, and far beyond any real distance.
CCPG_NO_TEMPLATE = 1e6


def ccpg_all_distances(features, labels, types, dist_fn, metric='euc'):
    """Pooled CCPG open set ('All'): the probes of the four conditions, each against the per-subject mean templates of
    its OWN condition's gallery (types in CCPG_CONDITIONS), stacked into one [n_probes, n_subjects] distance matrix
    (subjects = union over the conditions; a subject absent from a condition's gallery gets CCPG_NO_TEMPLATE).
    One threshold is then shared by every condition, as the 'Overall' row of SUSTech1K.
    Returns (dist, probe_lbls, template_lbls, probe_condition)."""
    labels, types = np.asarray(labels).astype(str), np.asarray(types).astype(str)
    blocks = []
    for cond, (probe_types, gallery_types) in CCPG_CONDITIONS.items():
        pm, gm = np.isin(types, probe_types), np.isin(types, gallery_types)
        tm, tl = openset.subject_templates(features[gm], labels[gm], normalize=metric == 'cos')
        blocks.append((cond, pm, dist_fn(features[pm], tm, metric), np.asarray(tl).astype(str)))
    ids = np.unique(np.concatenate([b[3] for b in blocks]))
    dist = np.full((sum(b[1].sum() for b in blocks), len(ids)), CCPG_NO_TEMPLATE, dtype=np.float64)
    probe_lbls, probe_cond, row = [], [], 0
    for cond, pm, d, tl in blocks:
        dist[row:row + len(d), np.searchsorted(ids, tl)] = d
        probe_lbls.append(labels[pm]); probe_cond += [cond] * len(d); row += len(d)
    return dist, np.concatenate(probe_lbls), ids, np.asarray(probe_cond)


def evaluate_CCPG(data, dataset, metric='euc', save_name=None, openset_cfg=None):
    msg_mgr = get_msg_mgr()

    feature, label, seq_type, view = data['embeddings'], data['labels'], data['types'], data['views']

    label = np.array(label)
    for i in range(len(view)):
        view[i] = view[i].split("_")[0]
    view_np = np.array(view)
    view_list = list(set(view))
    view_list.sort()

    view_num = len(view_list)

    probe_seq_dict = {'CCPG': [["U0_D0_BG", "U0_D0"], [
        "U3_D3"], ["U1_D0"], ["U0_D0_BG"]]}

    gallery_seq_dict = {
        'CCPG': [["U1_D1", "U2_D2", "U3_D3"], ["U0_D3"], ["U1_D1"], ["U0_D0"]]}
    if dataset not in (probe_seq_dict or gallery_seq_dict):
        raise KeyError("DataSet %s hasn't been supported !" % dataset)
    num_rank = 5
    acc = np.zeros([len(probe_seq_dict[dataset]),
                   view_num, view_num, num_rank]) - 1.

    ap_save = []
    cmc_save = []
    minp = []
    for (p, probe_seq) in enumerate(probe_seq_dict[dataset]):
        # for gallery_seq in gallery_seq_dict[dataset]:
        gallery_seq = gallery_seq_dict[dataset][p]
        gseq_mask = np.isin(seq_type, gallery_seq)
        gallery_x = feature[gseq_mask, :]
        # print("gallery_x", gallery_x.shape)
        gallery_y = label[gseq_mask]
        gallery_view = view_np[gseq_mask]

        pseq_mask = np.isin(seq_type, probe_seq)
        probe_x = feature[pseq_mask, :]
        probe_y = label[pseq_mask]
        probe_view = view_np[pseq_mask]

        msg_mgr.log_info(
            ("gallery length", len(gallery_y), gallery_seq, "probe length", len(probe_y), probe_seq))
        distmat = cuda_dist(probe_x, gallery_x, metric).cpu().numpy()
        # cmc, ap = evaluate(distmat, probe_y, gallery_y, probe_view, gallery_view)
        cmc, ap, inp = evaluate_many(
            distmat, probe_y, gallery_y, probe_view, gallery_view)
        ap_save.append(ap)
        cmc_save.append(cmc[0])
        minp.append(inp)

    # print(ap_save, cmc_save)

    msg_mgr.log_info(
        '===Rank-1 (Exclude identical-view cases for Person Re-Identification)===')
    msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
        cmc_save[0]*100, cmc_save[1]*100, cmc_save[2]*100, cmc_save[3]*100))

    msg_mgr.log_info(
        '===mAP (Exclude identical-view cases for Person Re-Identification)===')
    msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
        ap_save[0]*100, ap_save[1]*100, ap_save[2]*100, ap_save[3]*100))

    msg_mgr.log_info(
        '===mINP (Exclude identical-view cases for Person Re-Identification)===')
    msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' %
                     (minp[0]*100, minp[1]*100, minp[2]*100, minp[3]*100))

    for (p, probe_seq) in enumerate(probe_seq_dict[dataset]):
        # for gallery_seq in gallery_seq_dict[dataset]:
        gallery_seq = gallery_seq_dict[dataset][p]
        for (v1, probe_view) in enumerate(view_list):
            for (v2, gallery_view) in enumerate(view_list):
                gseq_mask = np.isin(seq_type, gallery_seq) & np.isin(
                    view, [gallery_view])
                gallery_x = feature[gseq_mask, :]
                gallery_y = label[gseq_mask]

                pseq_mask = np.isin(seq_type, probe_seq) & np.isin(
                    view, [probe_view])
                probe_x = feature[pseq_mask, :]
                probe_y = label[pseq_mask]

                dist = cuda_dist(probe_x, gallery_x, metric)
                idx = dist.sort(1)[1].cpu().numpy()
                # print(p, v1, v2, "\n")
                acc[p, v1, v2, :] = np.round(
                    np.sum(np.cumsum(np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]], 1) > 0,
                           0) * 100 / dist.shape[0], 2)
    result_dict = {}
    for i in range(1):
        msg_mgr.log_info(
            '===Rank-%d (Include identical-view cases)===' % (i + 1))
        msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
            np.mean(acc[0, :, :, i]),
            np.mean(acc[1, :, :, i]),
            np.mean(acc[2, :, :, i]),
            np.mean(acc[3, :, :, i])))
    for i in range(1):
        msg_mgr.log_info(
            '===Rank-%d (Exclude identical-view cases)===' % (i + 1))
        msg_mgr.log_info('CL: %.3f,\tUP: %.3f,\tDN: %.3f,\tBG: %.3f' % (
            de_diag(acc[0, :, :, i]),
            de_diag(acc[1, :, :, i]),
            de_diag(acc[2, :, :, i]),
            de_diag(acc[3, :, :, i])))
    result_dict["scalar/test_accuracy/CL"] = acc[0, :, :, i]
    result_dict["scalar/test_accuracy/UP"] = acc[1, :, :, i]
    result_dict["scalar/test_accuracy/DN"] = acc[2, :, :, i]
    result_dict["scalar/test_accuracy/BG"] = acc[3, :, :, i]
    np.set_printoptions(precision=2, floatmode='fixed')
    for i in range(1):
        msg_mgr.log_info(
            '===Rank-%d of each angle (Exclude identical-view cases)===' % (i + 1))
        msg_mgr.log_info('CL: {}'.format(de_diag(acc[0, :, :, i], True)))
        msg_mgr.log_info('UP: {}'.format(de_diag(acc[1, :, :, i], True)))
        msg_mgr.log_info('DN: {}'.format(de_diag(acc[2, :, :, i], True)))
        msg_mgr.log_info('BG: {}'.format(de_diag(acc[3, :, :, i], True)))

    # Open set (openset.SU2024_CFG, as SUSTech1K): for each condition, one mean template per subject over the
    # condition's official gallery types (every view) and its official probes (every view); the same 50 fixed sets
    # of 21.5 % non-mated subjects (openset.SU2024_SPLITS['CCPG']) are removed from the gallery of every condition.
    os_cfg = {**openset.DEFAULT_CFG, 'su2024_similarity': ['euc'], **(openset_cfg or {})}
    feature32 = np.asarray(feature, np.float32)
    seq_type = np.asarray(seq_type)
    su_sets = openset.load_su2024_splits(dataset, os_cfg['su2024_splits'])
    msg_mgr.log_info('===Open-set (CCPG)=== non-mated sets: '
                     + (f'{len(su_sets)} fixed' if su_sets is not None else 'random'))
    dist_fn = lambda x, y, m: cuda_dist(np.asarray(x, np.float32), np.asarray(y, np.float32), m).cpu().numpy()
    os_results = {}
    for cond, (probe_seq, gallery_seq) in CCPG_CONDITIONS.items():
        pmask, gmask = np.isin(seq_type, probe_seq), np.isin(seq_type, gallery_seq)
        for sim in os_cfg['su2024_similarity']:
            res = openset.run_su2024(feature32[pmask], feature32[gmask], label[pmask], label[gmask], dist_fn,
                                     similarity=sim, localscore_k=0, cfg={'unknown_sets': su_sets})
            os_results.update({f'{name}_{cond}': r for name, r in res.items()})
        msg_mgr.log_info(f'{cond}: {pmask.sum()} probes, {gmask.sum()} gallery sequences, '
                         f'{len(np.unique(label[gmask]))} subjects')
    # 'All': the four conditions at the same time (each probe against its condition's gallery, one shared threshold)
    for sim in os_cfg['su2024_similarity']:
        d_all, p_all, t_all, _ = ccpg_all_distances(feature32, label, seq_type, dist_fn, sim)
        name = 'su2024' + ('_cos' if sim == 'cos' else '')
        os_results.update(openset.run_protocol(-openset.to_similarity(d_all, sim), p_all, t_all,
                                               {**openset.SU2024_CFG, 'name': f'{name}_All', 'unknown_sets': su_sets}))
    msg_mgr.log_info(f'All: {len(p_all)} probes (CL+UP+DN+BG), {len(t_all)} subjects')
    for line in openset.format_summary(os_results):
        msg_mgr.log_info(line)
    for sim in os_cfg['su2024_similarity']:
        name = 'su2024' + ('_cos' if sim == 'cos' else '')
        conds = [os_results[f'{name}_{c}']['median'] for c in ['CL', 'UP', 'DN', 'BG']]
        msg_mgr.log_info(f'[{name}, mean of the 4 condition medians] ' + ' '.join(
            f'{k}={np.mean([c[k] for c in conds]):.2f}' for k in conds[0] if not k.startswith('n_')))
    result_dict.update(openset.to_scalars(os_results))
    path = openset.save_results(os_results, dataset, save_name or 'model', os_cfg['output_dir'], metric=metric,
                                features=feature32, labels=label, types=seq_type, views=view_np)
    msg_mgr.log_info(f'Open-set results saved to {os.path.abspath(path)}')
    return result_dict


def evaluate_CCGR_MINI(data, dataset, metric='euc', save_name=None, openset_cfg=None,
                       partition='./datasets/CCGR-MINI/CCGR-MINI.json'):
    """CCGR-MINI: official closed-set protocol (ShinanZou/CCGR, CCGR-Benchmark branch) + open-set protocol.

    The test sequences whose 'id-type-view' key is listed in GALLERY_SET form the gallery (2 per subject);
    every other test sequence is a probe. Closed set: Rank-1/5/10, mAP and mINP on the full gallery (as the
    official evaluator). Open set: as Gait3D/GREW (closed_and_openset), su2024 with the fixed sets of
    openset.SU2024_SPLITS['CCGR-MINI'] (21.5 % non-mated, one mean template per subject).
    """
    import json
    msg_mgr = get_msg_mgr()
    features, labels, types, views = data['embeddings'], data['labels'], data['types'], data['views']
    with open(partition, 'rb') as f:
        gallery_set = set(json.load(f)['GALLERY_SET'])
    probe_mask = np.array(['-'.join([lab, typ, vie]) not in gallery_set
                           for lab, typ, vie in zip(labels, types, views)])
    labels = np.asarray(labels)
    msg_mgr.log_info(f"CCGR-MINI: {probe_mask.sum()} probes, {(~probe_mask).sum()} gallery sequences")
    # legacy10 is specific to the old Gait3D evaluation
    openset_cfg = {'legacy_split': False, **(openset_cfg or {})}
    return closed_and_openset(features[probe_mask], features[~probe_mask], labels[probe_mask],
                              labels[~probe_mask], dataset, metric, save_name, openset_cfg)


def evaluate_scoliosis(data, dataset, metric='euc'):

    msg_mgr = get_msg_mgr()
    
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

    logits = np.array(data['embeddings'])
    labels = data['types']
    
    # Label mapping: negative->0, neutral->1, positive->2  
    label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    true_ids = np.array([label_map[status] for status in labels])
    
    pred_ids = np.argmax(logits.mean(-1), axis=-1)
    
    # Calculate evaluation metrics
    # Total Accuracy: proportion of correctly predicted samples among all samples
    accuracy = accuracy_score(true_ids, pred_ids)
    
    # Macro-average Precision: average of precision scores for each class
    precision = precision_score(true_ids, pred_ids, average='macro', zero_division=0)
    
    # Macro-average Recall: average of recall scores for each class  
    recall = recall_score(true_ids, pred_ids, average='macro', zero_division=0)
    
    # Macro-average F1: average of F1 scores for each class
    f1 = f1_score(true_ids, pred_ids, average='macro', zero_division=0)
    
    # Confusion matrix (for debugging)
    # cm = confusion_matrix(true_ids, pred_ids, labels=[0, 1, 2])
    # class_names = ['Negative', 'Neutral', 'Positive']
    
    # Print results
    msg_mgr.log_info(f"Total Accuracy: {accuracy*100:.2f}%")
    msg_mgr.log_info(f"Macro-avg Precision: {precision*100:.2f}%") 
    msg_mgr.log_info(f"Macro-avg Recall: {recall*100:.2f}%")
    msg_mgr.log_info(f"Macro-avg F1 Score: {f1*100:.2f}%")
    
    return {
        "scalar/test_accuracy/": accuracy,
        "scalar/test_precision/": precision, 
        "scalar/test_recall/": recall,
        "scalar/test_f1/": f1
    }

def evaluate_FreeGait(data, dataset, metric='euc'):
    msg_mgr = get_msg_mgr()

    features, labels, cams, time_seqs = data['embeddings'], data['labels'], data['types'], data['views']
    import json
    probe_sets = json.load(
        open('./datasets/FreeGait/FreeGait.json', 'rb'))['PROBE_SET']
    
    probe_mask = []
    for id, ty, sq in zip(labels, cams, time_seqs):
        if '-'.join([id, ty, sq]) in probe_sets:
            probe_mask.append(True)
        else:
            probe_mask.append(False)
    probe_mask = np.array(probe_mask)

    # probe_features = features[:probe_num]
    probe_features = features[probe_mask]
    # gallery_features = features[probe_num:]
    gallery_features = features[~probe_mask]
    # probe_lbls = np.asarray(labels[:probe_num])
    # gallery_lbls = np.asarray(labels[probe_num:])
    probe_lbls = np.asarray(labels)[probe_mask]
    gallery_lbls = np.asarray(labels)[~probe_mask]

    results = {}
    msg_mgr.log_info(f"The test metric you choose is {metric}.")
    dist = cuda_dist(probe_features, gallery_features, metric).cpu().numpy()
    cmc, all_AP, all_INP = evaluate_rank(dist, probe_lbls, gallery_lbls)

    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    for r in [1, 5, 10]:
        results['scalar/test_accuracy/Rank-{}'.format(r)] = cmc[r - 1] * 100
    results['scalar/test_accuracy/mAP'] = mAP * 100
    results['scalar/test_accuracy/mINP'] = mINP * 100

    # print_csv_format(dataset_name, results)
    msg_mgr.log_info(results)
    return results
