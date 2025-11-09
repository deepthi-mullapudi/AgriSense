
from collections import Counter 
import numpy as np

##########################
# 3. Custom Decision Tree Regressor (Helper Class)
#    --- OPTIMIZED ---
#################################################################

class Node:
    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, *, value=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None


class CustomDecisionTreeRegressor:
  
    def __init__(self, min_samples_split=2, max_depth=100, n_feats=None, max_thresholds=20):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_feats = n_feats
        self.max_thresholds = max_thresholds # Max thresholds to check per feature
        self.root = None
        
    def compute_feature_importances(self, feature_importances):
            """
            Recursively accumulate feature importance for each split in the tree.
            Importance is based on variance reduction at splitting nodes.
            """
            def traverse(node):
                if node.is_leaf_node():
                    return

                # Add importance to the feature used for this split
                feature_importances[node.feature_idx] += 1

                # Continue down the tree
                traverse(node.left)
                traverse(node.right)

            traverse(self.root)
            return feature_importances
        
    
    def fit(self, X, y):
        self.n_feats = X.shape[1] if not self.n_feats else min(self.n_feats, X.shape[1])
        self.root = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape

        if (depth >= self.max_depth or 
            n_samples < self.min_samples_split or
            len(np.unique(y)) == 1):
            return Node(value=self._calculate_leaf_value(y))

        feat_idxs = np.random.choice(n_features, self.n_feats, replace=False)
        
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)
        
        if best_feat is None:
            return Node(value=self._calculate_leaf_value(y))

        left_idxs = X[:, best_feat] <= best_thresh
        right_idxs = X[:, best_feat] > best_thresh
        
        if not np.any(left_idxs) or not np.any(right_idxs):
             return Node(value=self._calculate_leaf_value(y))

        left_tree = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right_tree = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        
        return Node(feature_idx=best_feat, threshold=best_thresh, left=left_tree, right=right_tree)
    
        


    def _best_split(self, X, y, feat_idxs):
        """
        --- OPTIMIZED: ---
        Finds the best split by sampling thresholds instead of checking all unique values.
        """
        best_gain = -np.inf
        split_idx, split_thresh = None, None
        
        current_variance = np.var(y)
        
        for feat_idx in feat_idxs:
            # --- START OPTIMIZATION ---
            feature_values = X[:, feat_idx]
            unique_values = np.unique(feature_values)
            
            if len(unique_values) > self.max_thresholds:
                # Too many unique values, so we sample thresholds.
                # Using percentiles is a robust way to handle skewed data.
                percentiles = np.linspace(0, 100, self.max_thresholds + 1)[1:-1] # Get 19 points
                thresholds = np.percentile(feature_values, percentiles)
                thresholds = np.unique(thresholds) # Ensure we don't check same value
            else:
                # Not many unique values, so we check them all (as before)
                thresholds = unique_values
            # --- END OPTIMIZATION ---
            
            for threshold in thresholds:
                left_idxs = X[:, feat_idx] <= threshold
                right_idxs = X[:, feat_idx] > threshold
                
                if not np.any(left_idxs) or not np.any(right_idxs):
                    continue
                
                n = len(y)
                n_l, n_r = np.sum(left_idxs), np.sum(right_idxs)
                
                # Handle zero-variance case
                var_l = np.var(y[left_idxs]) if n_l > 0 else 0
                var_r = np.var(y[right_idxs]) if n_r > 0 else 0

                weighted_variance = (n_l / n) * var_l + (n_r / n) * var_r
                
                variance_reduction = current_variance - weighted_variance
                
                if variance_reduction > best_gain:
                    best_gain = variance_reduction
                    split_idx = feat_idx
                    split_thresh = threshold
        
        return split_idx, split_thresh

    def _calculate_leaf_value(self, y):
        return np.mean(y)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        
        if x[node.feature_idx] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            # --- BUGFIX: Was 'self.traverse_tree' (no underscore) ---
            return self._traverse_tree(x, node.right)


#################################################################
# 4. Custom Random Forest Regressor
#    --- UPDATED: To pass optimization parameter ---
#################################################################

class CustomRandomForestRegressor:
    # --- NEW: Added max_thresholds ---
    def __init__(self, n_trees=100, min_samples_split=2, max_depth=100, n_feats=None, max_thresholds=20):
        self.n_trees = n_trees
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_feats = n_feats
        self.max_thresholds = max_thresholds # Store parameter
        self.trees = []
    
   
    @property
    def feature_importances_(self):
        n_features = self.n_features_  # use full feature count
        importances = np.zeros(n_features)

        for tree in self.trees:
            tree.compute_feature_importances(importances)

        importances = importances / np.sum(importances)
        return importances


    def fit(self, X, y):
        self.n_features_ = X.shape[1]

        self.trees = []
        for i in range(self.n_trees):
            tree = CustomDecisionTreeRegressor(
                min_samples_split=self.min_samples_split,
                max_depth=self.max_depth,
                n_feats=self.n_feats,
                max_thresholds=self.max_thresholds # <-- Pass it down
            )
            X_sample, y_sample = self._bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, size=n_samples, replace=True)
        return X[idxs], y[idxs]

    def predict(self, X):
        if not self.trees:
             raise RuntimeError("Model has not been fitted yet.")
        
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds_transposed = tree_preds.T
        y_pred = [np.mean(preds) for preds in tree_preds_transposed]
        return np.array(y_pred)