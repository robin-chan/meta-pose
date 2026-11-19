import json
import argparse
import numpy as np

from easydict import EasyDict as edict
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, roc_curve, precision_recall_curve, auc, f1_score

from datasets.linemod_dataset import LinemodOccluded as LMO

#—————————————————————————————————————————#
# Meta Classification for Pose Estimation #
#—————————————————————————————————————————#

def load_data(scene_id=2, split='test'):
    
    # Load keypoints dataset
    load_path = f'data/keypoints_datasets/{split}/keypoints_dataset_scene_{scene_id}.json'
    print(f"Loading data from {load_path}")
    with open(load_path, 'r') as infile:
        loaded_data = json.load(infile)
    
    # Convert keys to integers and lists to numpy arrays for easier processing
    keypoints_data = {int(obj): loaded_data[obj] for obj in loaded_data.keys()}
    for obj, obj_data in keypoints_data.items():
        for key, val in obj_data.items():
            keypoints_data[obj][key] = np.array(val)

    return keypoints_data


def compute_metrics_baseline(data):
    # X = np.mean(data['confidences_pred'], axis=1)
    X = np.max(data['confidences_pred'], axis=1)
    X = (X - X.min()) / (X.max() - X.min())  # Normalize to [0, 1]
    X = np.stack((X, 1-X), axis=1)
    return X


def failure_detection_baseline(X, y, n_splits=5, seed=42):
    y = np.array(y)
    acc = []; f1 = []; auroc = []; auprc = []

    k_folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for run, (test_idx, train_idx) in enumerate(k_folds.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        dec_t = evaluation_metrics(y_train, X_train, print_metrics=False, return_decision_threshold=True)
        eval = evaluation_metrics(y_test, X_test, print_metrics=False, decision_threshold=dec_t)
        auroc.append(eval['auroc'] * 100)
        acc.append(eval['accuracy'] * 100)
        auprc.append(eval['auprc'] * 100)
        f1.append(eval['f1'] * 100)

    print(X.shape, y.shape)
    eval = evaluation_metrics(y, X, print_metrics=False)
    acc = eval['accuracy'] * 100
    f1 = eval['f1'] * 100
    auroc = eval['auroc'] * 100
    auprc = eval['auprc'] * 100

    print('\nBaseline:')
    print(f"Accuracy: {np.mean(acc):.3f} ± {np.std(acc):.3f}")
    print(f"F1 Score: {np.mean(f1):.3f} ± {np.std(f1):.3f}")
    print(f"AUROC: {np.mean(auroc):.3f} ± {np.std(auroc):.3f}")
    print(f"AUPRC: {np.mean(auprc):.3f} ± {np.std(auprc):.3f}")

    return {
        "accuracy": (np.mean(acc), np.std(acc)),
        "f1": (np.mean(f1), np.std(f1)),
        "auroc": (np.mean(auroc), np.std(auroc)),
        "auprc": (np.mean(auprc), np.std(auprc)),
        "y_proba": (np.nanmean(X[:, 1], axis=0), np.nanstd(X[:, 1], axis=0)),
    }



def compute_meta_pose_features(data):

    dist_reproj = np.linalg.norm(data['kpts_2d_pred'] - data['kpts_2d_repr'], axis=-1)
    dist_reproj = dist_reproj * data['tvecs_pred'][:, 2][:, None]

    rel_dist_all = []
    dir_all = []
    n_kpts = data['kpts_2d_pred'].shape[1]
    for i in range(n_kpts):
        for j in range(i+1, n_kpts):
            rel_dist = np.linalg.norm(data['kpts_2d_pred'][:, i] - data['kpts_2d_pred'][:, j], axis=-1)
            rel_dist_all.append(rel_dist)
            dir_vec = (data['kpts_2d_pred'][:, i] - data['kpts_2d_pred'][:, j])  
            dev_vec = dir_vec / (rel_dist[:, None] + 1e-8) # Normalize, small eps for safe division
            dir_all.append(dir_vec)
    rel_dist_all = np.array(rel_dist_all).T # relative distance between predicted keypoints
    rel_dist_all = rel_dist_all * data['tvecs_pred'][:, 2][:, None]
    dir_all_x, dir_all_y = np.array(dir_all).T[0], np.array(dir_all).T[1] # direction vectors

    dist_render = np.linalg.norm(data['kpts_2d_pred'] - data['kpts_2d_pred_render'], axis=-1)
    dist_render = dist_render * data['tvecs_pred'][:, 2][:, None]

    centroids = (data['kpts_2d_pred'] + data['kpts_2d_repr'] + data['kpts_2d_pred_render']) / 3
    pred_distances = np.linalg.norm(data['kpts_2d_pred'] - centroids, axis=-1)
    est_distances = np.linalg.norm(data['kpts_2d_repr'] - centroids, axis=-1)
    render_distances = np.linalg.norm(data['kpts_2d_pred_render'] - centroids, axis=-1)
    centroids_spread = np.mean([pred_distances, est_distances, render_distances], axis=0)
    centroids_spread = centroids_spread * data['tvecs_pred'][:, 2][:, None]

    """Feature selection:"""
    X = np.array([]).reshape(len(data['kpts_2d_pred']), 0) # initialize empty feature array
    X = np.concatenate((X, rel_dist_all), axis=1)  # Add relative distances as features
    X = np.concatenate((X, dist_reproj), axis=1) # Add reprojection errors as features
    # X = np.concatenate((X, rel_dist_all, dir_all_x, dir_all_y), axis=1)
    # X = np.concatenate((X, dist_render), axis=1)  # Add render distances as a features
    # X = np.concatenate((X, np.mean(dist_render, axis=-1)[:, None]), axis=1) # estimated 2D keypoints
    # X = np.concatenate((X, np.var(dist_render, axis=-1)[:, None]), axis=1) # estimated 2D keypoints
    # X = np.concatenate((X, np.max(dist_render, axis=-1)[:, None]), axis=1) # estimated 2D keypoints
    # X = np.concatenate((X, np.min(dist_render, axis=-1)[:, None]), axis=1) # estimated 2D keypoints
    X = np.concatenate((X, data['Rvecs_pred']), axis=1) # predicted rotation vectors
    X = np.concatenate((X, data['tvecs_pred']), axis=1) # predicted translation vectors
    X = np.concatenate((X, 1 - data['confidences_pred']), axis=1) # Add keypoint confidences on input image
    X = np.concatenate((X, data['confidences_pred_render']), axis=1) # Add keypoint confidences on render
    X = np.concatenate((X, centroids_spread), axis=1)  # Add centroids spread as a features
    X = np.concatenate((X, data['kpts_2d_pred_dist_mask'] * data['tvecs_pred'][:, 2][:, None]), axis=1) # Add distance mask as a feature
    X = np.concatenate((X, (data['silhouette_chamfer'] * data['tvecs_pred'][:, 2])[:, None]), axis=1) # Add distance mask as a feature
    X = np.concatenate((X, (1 - data['silhouette_coverage'])[:, None]), axis=1)

    return X

def evaluation_metrics(y, y_proba, decision_threshold=None, print_metrics=False, return_decision_threshold=False):
    # Compute FPR at TPR=0.95
    fpr, tpr, _ = roc_curve(y, y_proba[:, 1])
    auroc = auc(fpr, tpr)
    idx = np.searchsorted(tpr, 0.95)
    fpr95 = fpr[idx] if idx < len(fpr) else fpr[-1]
    precision, recall, _ = precision_recall_curve(y, y_proba[:, 1])
    auprc = auc(recall, precision)
    
    if decision_threshold is None:
        best_accuracy = 0; best_f1 = 0
        best_threshold = 0.5
        for threshold in np.linspace(0, 1, 101):
            y_pred = (y_proba[:, 1] > threshold).astype(int)
            acc = accuracy_score(y, y_pred)
            f1 = f1_score(y, y_pred)
            if acc + f1 > best_accuracy + best_f1:
                best_accuracy = acc
                best_f1 = f1
                best_threshold = threshold
        decision_threshold = best_threshold
    
    if return_decision_threshold:
        return decision_threshold

    else:
        y_pred = (y_proba[:, 1] > decision_threshold).astype(int)
        accuracy = accuracy_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        if print_metrics:
            print("\nAccuracy:", accuracy)
            print("F1 Score:", f1)
            print("AUROC:", auroc)
            print("AUPRC:", auprc)
            print(f"FPR@TPR=0.95: {fpr95:.4f}")

        return {"accuracy": accuracy, "f1": f1, "auroc": auroc, "auprc": auprc, "fpr95": fpr95}

def clean_features(X, clip_percentile=99):
    """Replace inf/-inf with nan, impute with column median, then clip outliers
    so a few extreme values don't blow up StandardScaler / LogisticRegression."""
    X = np.array(X, dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    col_median = np.nanmedian(X, axis=0)
    col_median = np.nan_to_num(col_median, nan=0.0)  # columns that are entirely non-finite
    nan_rows, nan_cols = np.where(np.isnan(X))
    X[nan_rows, nan_cols] = col_median[nan_cols]
    lower, upper = np.percentile(X, [100 - clip_percentile, clip_percentile], axis=0)
    return np.clip(X, lower, upper)

def failure_detection(X, y, seed=42, n_splits=5):
    meta_model = LogisticRegression(
        solver='liblinear',
        max_iter=10000,
        penalty='l2',
        C=.5,
    )

    k_folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    # shuffle = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=seed)

    acc = []; f1 = []; auroc = []; auprc = []
    y_proba = np.full((k_folds.n_splits, len(y)), np.nan, dtype=float)

    for run, (test_idx, train_idx) in enumerate(k_folds.split(X, y)):
    # for run, (train_idx, test_idx) in enumerate(shuffle.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        X_train = clean_features(X_train)
        X_test = clean_features(X_test)

        scaler = preprocessing.StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        meta_model.fit(X_train_scaled, y_train)
        y_proba_train = meta_model.predict_proba(X_train_scaled)
        y_proba_test = meta_model.predict_proba(X_test_scaled)
        y_proba[run][test_idx] = y_proba_test[:, 1]

        dec_t = evaluation_metrics(y_train, y_proba_train, print_metrics=False, return_decision_threshold=True)
        eval = evaluation_metrics(y_test, y_proba_test, print_metrics=False, decision_threshold=dec_t)
        
        auroc.append(eval['auroc'] * 100)
        acc.append(eval['accuracy'] * 100)
        auprc.append(eval['auprc'] * 100)
        f1.append(eval['f1'] * 100)

    print('\nCross-validated average:')
    print(f"Accuracy: {np.mean(acc):.3f} ± {np.std(acc):.3f}")
    print(f"F1 Score: {np.mean(f1):.3f} ± {np.std(f1):.3f}")
    print(f"AUROC: {np.mean(auroc):.3f} ± {np.std(auroc):.3f}")
    print(f"AUPRC: {np.mean(auprc):.3f} ± {np.std(auprc):.3f}")

    return {
        "accuracy": (np.mean(acc), np.std(acc)),
        "f1": (np.mean(f1), np.std(f1)),
        "auroc": (np.mean(auroc), np.std(auroc)),
        "auprc": (np.mean(auprc), np.std(auprc)),
        "y_proba": (np.nanmean(y_proba, axis=0), np.nanstd(y_proba, axis=0)),
    }


def main(args):

    # Load data
    data = load_data(args.scene, split=args.split)
    error_threshold = args.error
    seed = args.seed

    # compute results for all objects
    meta_pose_results = {}
    for obj in LMO.eval_labels:
        print(f"\nObject {obj} ({LMO.label2name[obj]}) Data statistics:")
        obj_data = data[obj]
        errors = obj_data['rotation_errors']
        failures = errors > error_threshold

        # Print error distribution
        n_high = np.sum(errors > error_threshold)
        n_low  = np.sum(errors <= error_threshold)
        total  = len(errors)
        print(f"Errors >  {error_threshold}: {n_high} ({n_high / total * 100:.1f}%)")
        print(f"Errors <= {error_threshold}: {n_low} ({n_low / total * 100:.1f}%)")
        print(f"Total samples: {total}")

        if args.baseline:
            baseline_features = compute_metrics_baseline(obj_data)
            meta_pose_results[obj] = failure_detection_baseline(baseline_features, failures)
        else:
            # Compute meta pose features and evaluate failure detection
            meta_pose_features = compute_meta_pose_features(obj_data)
            meta_pose_results[obj] = failure_detection(meta_pose_features, failures, seed)

    # Average results over all objects
    print("\nMean over all objects:")
    for metric in ['accuracy', 'f1', 'auroc', 'auprc']:
        metric_values = [meta_pose_results[obj][metric][0] for obj in LMO.eval_labels]
        print(f"{metric.capitalize()}: {np.mean(metric_values):.3f}")


if __name__=="__main__":

    parser = argparse.ArgumentParser(description='Meta Pose Classification')
    parser.add_argument('--scene', type=int, default=2, help='Scene ID')
    parser.add_argument('--split', type=str, default='test', help='Split')
    parser.add_argument('--balance', action='store_true', help='Use balanced subset')
    parser.add_argument('--no_outlier', action='store_true', help='Outlier removal')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--error', type=int, default=5, help='Error threshold')
    parser.add_argument('--baseline', action='store_true', help='Evaluate baseline')
    args = edict(vars(parser.parse_args()))

    main(args)