install.packages("ggplot2")
install.packages("dplyr")
install.packages("corrplot")
install.packages("tidyr")
library(ggplot2)
library(dplyr)
library(corrplot)
library(tidyr)

setwd("C:\\Users\\User\\Desktop\\ML")
concrete <- read.csv("concrete_data.csv")
getwd()
head(concrete)
dim(concrete)
names(concrete)




str(concrete)
summary(concrete)



colSums(is.na(concrete))
sum(duplicated(concrete))

View(duplicate_rows)

data_clean <- concrete[!duplicated(concrete), ]
dim(data_clean)
sum(duplicated(data_clean))


str(data_clean)
sapply(data_clean, is.numeric)


colSums(data_clean <= 0)
range(data_clean$age)


sum(data_clean$age < 1 | data_clean$age > 365)

par(mfrow = c(3, 3))


set.seed(123)



train_index <- sample(
  1:nrow(data_clean),
  size = 0.8 * nrow(data_clean)
)

training_data <- data_clean[train_index, ]

testing_data <- data_clean[-train_index, ]



dim(training_data)
dim(testing_data)





# Load additional package needed for silhouette score
# install.packages("cluster")
library(cluster)

# 1. Select clustering features (exclude target 'concrete_compressive_strength'
#    so clusters reflect mix formulation + curing age, not strength itself)
target_col <- "concrete_compressive_strength"
cluster_cols <- setdiff(names(data_clean), target_col)


X_train_raw <- training_data[, cluster_cols]
X_test_raw  <- testing_data[, cluster_cols]


# 2. Standardize using ONLY training mean and SD (prevents data leakage)
train_means <- sapply(X_train_raw, mean)
train_sds   <- sapply(X_train_raw, sd)

X_train_scaled <- scale(X_train_raw, center = train_means, scale = train_sds)
X_test_scaled  <- scale(X_test_raw,  center = train_means, scale = train_sds)


# 3. Evaluate k = 2 to 6 on training data (within-cluster SS & silhouette)
set.seed(123)
k_results <- data.frame(
  k = 2:6,
  tot_withinss = NA_real_,
  avg_silhouette = NA_real_
)


for (i in seq_along(k_results$k)) {
  k_val <- k_results$k[i]
  km_tmp <- kmeans(X_train_scaled, centers = k_val, nstart = 25)
  sil_tmp <- silhouette(km_tmp$cluster, dist(X_train_scaled))
  k_results$tot_withinss[i] <- km_tmp$tot.withinss
  k_results$avg_silhouette[i] <- mean(sil_tmp[, 3])
}

print(k_results)


# Optional: Elbow & Silhouette plots on training data
par(mfrow = c(1, 2))
plot(k_results$k, k_results$tot_withinss, type = "b", pch = 19,
     xlab = "Number of Clusters (k)", ylab = "Total Within-Cluster SS",
     main = "Elbow Plot (Train)")


plot(k_results$k, k_results$avg_silhouette, type = "b", pch = 19,
     xlab = "Number of Clusters (k)", ylab = "Average Silhouette Width",
     main = "Silhouette Score (Train)")
par(mfrow = c(1, 1))


# 4. Fit final K-Means model on training data (e.g., k = 3)
chosen_k <- 3


set.seed(123)


km_fit <- kmeans(X_train_scaled, centers = chosen_k, nstart = 25)



train_clusters <- km_fit$cluster

# Assign test set observations to nearest training cluster center
assign_clusters <- function(X_scaled_new, centers) {
  apply(X_scaled_new, 1, function(x_row) {
    sq_dists <- rowSums(sweep(centers, 2, x_row, "-")^2)
    which.min(sq_dists)
  })
}


test_clusters <- assign_clusters(X_test_scaled, km_fit$centers)


# Attach cluster labels to training and testing data frames
training_clustered <- training_data %>%
  mutate(cluster = factor(train_clusters))

testing_clustered <- testing_data %>%
  mutate(cluster = factor(test_clusters, levels = levels(training_clustered$cluster)))


# 5. Compare cluster sizes and summarize feature + strength profiles
cat("\nTraining cluster counts:\n")
print(table(training_clustered$cluster))
cat("\nTesting cluster counts:\n")
print(table(testing_clustered$cluster))


train_profile_mean <- training_clustered %>%
  group_by(cluster) %>%
  summarise(
    n = n(),
    across(all_of(c(cluster_cols, target_col)), ~ round(mean(.x), 2)),
    .groups = "drop"
  )


train_profile_median <- training_clustered %>%
  group_by(cluster) %>%
  summarise(
    across(all_of(c(cluster_cols, target_col)), ~ round(median(.x), 2)),
    .groups = "drop"
  )

cat("\nTraining Cluster Mean Profiles:\n")

print(as.data.frame(train_profile_mean))

cat("\nTraining Cluster Median Profiles:\n")
print(as.data.frame(train_profile_median))

# 6. Visualize clusters in 2D using PCA (fit PCA on training data only)
pca_model <- prcomp(X_train_scaled, center = FALSE, scale. = FALSE)

var_exp <- round(100 * (pca_model$sdev^2) / sum(pca_model$sdev^2), 1)


train_pca_df <- data.frame(
  PC1 = pca_model$x[, 1],
  PC2 = pca_model$x[, 2],
  cluster = training_clustered$cluster,
  split = "Train"
)

test_scores <- as.matrix(X_test_scaled) %*% pca_model$rotation[, 1:2]

test_pca_df <- data.frame(
  PC1 = test_scores[, 1],
  PC2 = test_scores[, 2],
  cluster = testing_clustered$cluster,
  split = "Test"
)


centers_pca <- as.matrix(km_fit$centers) %*% pca_model$rotation[, 1:2]
centers_pca_df <- data.frame(
  PC1 = centers_pca[, 1],
  PC2 = centers_pca[, 2],
  cluster = factor(seq_len(chosen_k), levels = levels(training_clustered$cluster))
)


pca_both_df <- bind_rows(train_pca_df, test_pca_df)

ggplot(pca_both_df, aes(x = PC1, y = PC2, color = cluster)) +
  geom_point(alpha = 0.65, size = 2) +
  geom_point(
    data = centers_pca_df,
    aes(x = PC1, y = PC2),
    color = "black", shape = 4, size = 4, stroke = 1.5, inherit.aes = FALSE
  ) +
  facet_wrap(~ split) +
  labs(
    title = paste0("K-Means (k = ", chosen_k, ") Clusters Projected onto PCA Space"),
    x = paste0("PC1 (", var_exp[1], "% variance)"),
    y = paste0("PC2 (", var_exp[2], "% variance)"),
    color = "Cluster"
  ) +
  theme_minimal()



# Boxplot of compressive strength across clusters (Train)
ggplot(training_clustered, aes(x = cluster, y = .data[[target_col]], fill = cluster)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  labs(
    title = "Concrete Compressive Strength by Cluster (Training Set)",
    x = "Cluster",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()















library(cluster)
library(dplyr)

library(ggplot2)

# 1. Fit K-Means with k = 6 on training scaled features
chosen_k <- 6
set.seed(123)
km_fit_6 <- kmeans(X_train_scaled, centers = chosen_k, nstart = 25)


train_clusters_6 <- km_fit_6$cluster


# Assign test rows to nearest training cluster center
assign_clusters <- function(X_scaled_new, centers) {
  apply(X_scaled_new, 1, function(x_row) {
    sq_dists <- rowSums(sweep(centers, 2, x_row, "-")^2)
    which.min(sq_dists)
  })
}
test_clusters_6 <- assign_clusters(X_test_scaled, km_fit_6$centers)

# Attach cluster labels (levels 1..6)
cluster_levels_6 <- as.character(seq_len(chosen_k))
training_clustered_6 <- training_data %>%
  mutate(cluster = factor(train_clusters_6, levels = cluster_levels_6))


testing_clustered_6 <- testing_data %>%
  mutate(cluster = factor(test_clusters_6, levels = cluster_levels_6))

# Print counts and percentages
cat("\nTraining cluster counts (k = 6):\n")

print(table(training_clustered_6$cluster))


cat("\nTesting cluster counts (k = 6):\n")

print(table(testing_clustered_6$cluster))


# 2. Plot Cluster Sizes (Train vs. Test bar chart with counts)
sizes_df <- bind_rows(
  training_clustered_6 %>% count(cluster, name = "count") %>% mutate(split = "Train"),
  testing_clustered_6  %>% count(cluster, name = "count") %>% mutate(split = "Test")
)


ggplot(sizes_df, aes(x = cluster, y = count, fill = cluster)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  geom_text(aes(label = count), vjust = -0.4, size = 3.5) +
  facet_wrap(~ split, scales = "free_y") +
  labs(
    title = "Cluster Sizes Across Training and Testing Sets (k = 6)",
    x = "Cluster",
    y = "Number of Observations"
  ) +
  expand_limits(y = max(sizes_df$count) * 1.15) +
  theme_minimal()

# 3. Plot 2D PCA Projection (fitted on training scaled features only)
pca_model_6 <- prcomp(X_train_scaled, center = FALSE, scale. = FALSE)

var_exp_6 <- round(100 * (pca_model_6$sdev^2) / sum(pca_model_6$sdev^2), 1)

train_pca_6 <- data.frame(
  PC1 = pca_model_6$x[, 1],
  PC2 = pca_model_6$x[, 2],
  cluster = training_clustered_6$cluster,
  split = "Train"
)


test_scores_6 <- as.matrix(X_test_scaled) %*% pca_model_6$rotation[, 1:2]
test_pca_6 <- data.frame(
  PC1 = test_scores_6[, 1],
  PC2 = test_scores_6[, 2],
  cluster = testing_clustered_6$cluster,
  split = "Test"
)

centers_pca_6 <- as.matrix(km_fit_6$centers) %*% pca_model_6$rotation[, 1:2]
centers_pca_df_6 <- data.frame(
  PC1 = centers_pca_6[, 1],
  PC2 = centers_pca_6[, 2],
  cluster = factor(cluster_levels_6, levels = cluster_levels_6)
)


pca_both_6 <- bind_rows(train_pca_6, test_pca_6)

ggplot(pca_both_6, aes(x = PC1, y = PC2, color = cluster)) +
  geom_point(alpha = 0.65, size = 2) +
  geom_point(
    data = centers_pca_df_6,
    aes(x = PC1, y = PC2),
    color = "black", shape = 4, size = 4, stroke = 1.5, inherit.aes = FALSE
  ) +
  facet_wrap(~ split) +
  labs(
    title = "K-Means (k = 6) Clusters Projected onto PCA Space",
    x = paste0("PC1 (", var_exp_6[1], "% variance)"),
    y = paste0("PC2 (", var_exp_6[2], "% variance)"),
    color = "Cluster"
  ) +
  theme_minimal()







library(ggplot2)

library(dplyr)

library(tidyr)


target_col <- "concrete_compressive_strength"



# 1. Prepare training data only (no cluster labels)
train_eda <- training_data %>%
  mutate(
    w_c_ratio = water / cement,
    age_group = cut(
      age,
      breaks = c(-Inf, 7, 28, 90, Inf),
      labels = c("<= 7 days", "8-28 days", "29-90 days", "> 90 days")
    )
  )


# 2. Plot 1: Water-to-Cement Ratio vs. Compressive Strength (Overall Scatter)
p1 <- ggplot(train_eda, aes(x = w_c_ratio, y = .data[[target_col]])) +
  geom_point(alpha = 0.55, color = "#2b5c8f", size = 1.8) +
  labs(
    title = "Compressive Strength vs. Water-to-Cement Ratio (Train)",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()
print(p1)


# 3. Plot 2: Water-to-Cement Ratio vs. Compressive Strength by Curing Age Group
p2 <- ggplot(train_eda, aes(x = w_c_ratio, y = .data[[target_col]])) +
  geom_point(alpha = 0.6, color = "#2b5c8f", size = 1.7) +
  facet_wrap(~ age_group, nrow = 1) +
  labs(
    title = "Strength vs. Water-to-Cement Ratio Across Curing Age Groups (Train)",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()
print(p2)


# 4. Plot 3: Curing Age Group vs. Compressive Strength (Boxplot)
p3 <- ggplot(train_eda, aes(x = age_group, y = .data[[target_col]], fill = age_group)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  labs(
    title = "Compressive Strength by Curing Age Group (Train)",
    x = "Curing Age Group",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p3)

# 5. Plot 4: Curing Age (Days) vs. Compressive Strength (Scatter)
p4 <- ggplot(train_eda, aes(x = age, y = .data[[target_col]])) +
  geom_point(alpha = 0.55, color = "#7570b3", size = 1.8) +
  labs(
    title = "Compressive Strength vs. Curing Age in Days (Train)",
    x = "Curing Age (days)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p4)


# 6. Plot 5: All 7 Mix Ingredients vs. Compressive Strength (Faceted Scatter Grid)
ingredient_cols <- c(
  "cement",
  "blast_furnace_slag",
  "fly_ash",
  "water",
  "superplasticizer",
  "coarse_aggregate",
  "fine_aggregate"
)


train_ing_long <- train_eda %>%
  select(all_of(ingredient_cols), all_of(target_col)) %>%
  pivot_longer(
    cols = all_of(ingredient_cols),
    names_to = "ingredient",
    values_to = "amount"
  )


p5 <- ggplot(train_ing_long, aes(x = amount, y = .data[[target_col]])) +
  geom_point(alpha = 0.45, color = "#377eb8", size = 1.5) +
  facet_wrap(~ ingredient, scales = "free_x", ncol = 3) +
  labs(
    title = "Mix Ingredients vs. Compressive Strength (Train)",
    x = "Ingredient Amount",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p5)


# 7. Plot 6: Individual Ingredient vs. Strength Scatter Plots (Printed One by One)
for (col_name in c(ingredient_cols, "w_c_ratio")) {
  p_ind <- ggplot(train_eda, aes(x = .data[[col_name]], y = .data[[target_col]])) +
    geom_point(alpha = 0.55, color = "#1b9e77", size = 1.8) +
    labs(
      title = paste("Compressive Strength vs.", col_name, "(Train)"),
      x = col_name,
      y = "Compressive Strength (MPa)"
    ) +
    theme_minimal()
  print(p_ind)
}

# 8. Plot 7: Pearson Correlation Bar Chart with Compressive Strength (Train)
cor_df <- data.frame(
  variable = c(ingredient_cols, "age", "w_c_ratio"),
  correlation = sapply(c(ingredient_cols, "age", "w_c_ratio"), function(col_name) {
    cor(train_eda[[col_name]], train_eda[[target_col]], use = "complete.obs")
  })
) %>%
  mutate(
    abs_cor = abs(correlation),
    direction = ifelse(correlation >= 0, "Positive", "Negative"),
    variable = reorder(variable, abs_cor)
  )

p_cor <- ggplot(cor_df, aes(x = variable, y = correlation, fill = direction)) +
  geom_col(width = 0.65) +
  geom_text(
    aes(label = round(correlation, 2)),
    hjust = ifelse(cor_df$correlation >= 0, -0.15, 1.15),
    size = 3.3
  ) +
  coord_flip() +
  ylim(min(cor_df$correlation) - 0.12, max(cor_df$correlation) + 0.12) +
  labs(
    title = "Correlation with Compressive Strength (Train)",
    x = NULL,
    y = "Pearson Correlation (r)",
    fill = "Direction"
  ) +
  theme_minimal()
print(p_cor)




library(ggplot2)
library(dplyr)
library(tidyr)


target_col <- "concrete_compressive_strength"


# 1. Prepare training data only (no cluster labels)
train_hm <- training_data %>%
  mutate(
    w_c_ratio = water / cement,
    w_c_bin = cut(
      w_c_ratio,
      breaks = c(-Inf, 0.50, 0.70, 0.90, Inf),
      labels = c("<= 0.50", "0.51 - 0.70", "0.71 - 0.90", "> 0.90")
    ),
    age_group = cut(
      age,
      breaks = c(-Inf, 7, 28, 90, Inf),
      labels = c("<= 7 days", "8-28 days", "29-90 days", "> 90 days")
    )
  )

# 2. Heatmap 1: Correlation Matrix Heatmap (Train)
num_cols <- c(
  "cement",
  "blast_furnace_slag",
  "fly_ash",
  "water",
  "superplasticizer",
  "coarse_aggregate",
  "fine_aggregate",
  "age",
  "w_c_ratio",
  target_col
)

cor_mat <- cor(train_hm[, num_cols], use = "complete.obs")
cor_long <- as.data.frame(as.table(cor_mat))

names(cor_long) <- c("Var1", "Var2", "corr")


# Keep clean display order
cor_long$Var1 <- factor(cor_long$Var1, levels = num_cols)
cor_long$Var2 <- factor(cor_long$Var2, levels = rev(num_cols))


p_hm_corr <- ggplot(cor_long, aes(x = Var1, y = Var2, fill = corr)) +
  geom_tile(color = "white", linewidth = 0.4) +
  geom_text(aes(label = sprintf("%.2f", corr)), size = 2.8, color = "black") +
  scale_fill_gradient2(
    low = "#2b5c8f", mid = "white", high = "#d95f02",
    midpoint = 0, limits = c(-1, 1), name = "Pearson r"
  ) +
  labs(
    title = "Correlation Heatmap of Concrete Mix Variables & Strength (Train)",
    x = NULL,
    y = NULL
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
    panel.grid = element_blank()
  )



print(p_hm_corr)



# 3. Heatmap 2: Joint Influence Heatmap (Curing Age Group vs. Water-to-Cement Bin)
joint_hm_df <- train_hm %>%
  group_by(age_group, w_c_bin, .drop = FALSE) %>%
  summarise(
    mean_strength = mean(.data[[target_col]], na.rm = TRUE),
    .groups = "drop"
  )




p_hm_joint <- ggplot(joint_hm_df, aes(x = w_c_bin, y = age_group, fill = mean_strength)) +
  geom_tile(color = "white", linewidth = 0.6) +
  geom_text(
    aes(label = ifelse(is.nan(mean_strength), "NA", sprintf("%.1f", mean_strength))),
    size = 3.5, color = "black"
  ) +
  scale_fill_gradient(
    low = "#edf8fb", high = "#005a32",
    na.value = "grey90", name = "Mean Strength\n(MPa)"
  ) +
  labs(
    title = "Mean Compressive Strength: Curing Age vs. Water-to-Cement Ratio (Train)",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Curing Age Group"
  ) +
  theme_minimal() +
  theme(panel.grid = element_blank())


print(p_hm_joint)


#3#333333333333333333333333333333333333333333333333333333333333333333333333333333333333



library(cluster)

library(dplyr)
library(ggplot2)


target_col <- "concrete_compressive_strength"
cluster_cols <- setdiff(names(training_data), target_col)


# 1. Scale training features and fit K-Means with k = 3 (training data only)
train_means <- sapply(training_data[, cluster_cols], mean)


train_sds   <- sapply(training_data[, cluster_cols], sd)


X_train_scaled <- scale(training_data[, cluster_cols], center = train_means, scale = train_sds)


set.seed(123)


km3 <- kmeans(X_train_scaled, centers = 3, nstart = 25)


# 2. Build training EDA table with 3 clusters, w/c ratio, and age groups
train_c3_eda <- training_data %>%
  mutate(
    cluster = factor(km3$cluster, levels = c("1", "2", "3")),
    w_c_ratio = water / cement,
    age_group = cut(
      age,
      breaks = c(-Inf, 7, 28, 90, Inf),
      labels = c("<= 7 days", "8-28 days", "29-90 days", "> 90 days")
    )
  )

# 3. Summary tables by cluster (Mean & Median)
cluster_means <- train_c3_eda %>%
  group_by(cluster) %>%
  summarise(
    n = n(),
    across(all_of(c(cluster_cols, "w_c_ratio", target_col)), ~ round(mean(.x), 2)),
    .groups = "drop"
  )



cluster_medians <- train_c3_eda %>%
  group_by(cluster) %>%
  summarise(
    across(all_of(c(cluster_cols, "w_c_ratio", target_col)), ~ round(median(.x), 2)),
    .groups = "drop"
  )

print(as.data.frame(cluster_means))

print(as.data.frame(cluster_medians))

# Joint table: Mean strength by Cluster and Curing Age Group
strength_by_c_age <- train_c3_eda %>%
  group_by(cluster, age_group) %>%
  summarise(
    n = n(),
    mean_strength = round(mean(.data[[target_col]]), 1),
    median_strength = round(median(.data[[target_col]]), 1),
    .groups = "drop"
  )


print(as.data.frame(strength_by_c_age))

# 4. Separate EDA Plots Across the 3 Clusters (no regression lines)

# Plot A: Strength boxplot by cluster
p_c3_box <- ggplot(train_c3_eda, aes(x = cluster, y = .data[[target_col]], fill = cluster)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  labs(
    title = "Compressive Strength Across 3 Clusters (Train)",
    x = "Cluster",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p_c3_box)

# Plot B: Water-to-cement ratio vs. strength colored by cluster
p_c3_wc_col <- ggplot(train_c3_eda, aes(x = w_c_ratio, y = .data[[target_col]], color = cluster)) +
  geom_point(alpha = 0.65, size = 1.8) +
  labs(
    title = "Strength vs. Water-to-Cement Ratio by Cluster (Train)",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)",
    color = "Cluster"
  ) +
  theme_minimal()

print(p_c3_wc_col)

# Plot C: Water-to-cement ratio vs. strength faceted by cluster
p_c3_wc_facet <- ggplot(train_c3_eda, aes(x = w_c_ratio, y = .data[[target_col]])) +
  geom_point(alpha = 0.6, color = "#2b5c8f", size = 1.7) +
  facet_wrap(~ cluster, nrow = 1) +
  labs(
    title = "Strength vs. Water-to-Cement Ratio Within Each Cluster (Train)",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p_c3_wc_facet)


# Plot D: Curing age group vs. strength faceted by cluster
p_c3_age_facet <- ggplot(train_c3_eda, aes(x = age_group, y = .data[[target_col]], fill = age_group)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  facet_wrap(~ cluster, nrow = 1) +
  labs(
    title = "Strength Across Curing Age Groups Within Each Cluster (Train)",
    x = "Curing Age Group",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p_c3_age_facet)


# Plot E: Cement vs. strength colored by cluster
p_c3_cem <- ggplot(train_c3_eda, aes(x = cement, y = .data[[target_col]], color = cluster)) +
  geom_point(alpha = 0.65, size = 1.8) +
  labs(
    title = "Strength vs. Cement by Cluster (Train)",
    x = "Cement (kg/m^3)",
    y = "Compressive Strength (MPa)",
    color = "Cluster"
  ) +
  theme_minimal()


print(p_c3_cem)


#nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn



library(cluster)


library(dplyr)

library(tidyr)
library(ggplot2)


target_col <- "concrete_compressive_strength"
cluster_cols <- setdiff(names(training_data), target_col)


# 1. Scale training features and fit K-Means with k = 3 (training data only)
train_means <- sapply(training_data[, cluster_cols], mean)
train_sds   <- sapply(training_data[, cluster_cols], sd)


X_train_scaled <- scale(training_data[, cluster_cols], center = train_means, scale = train_sds)



set.seed(123)


km3 <- kmeans(X_train_scaled, centers = 3, nstart = 25)




# 2. Prepare training data with cluster labels, w/c ratio, and age groups
train_c3_plot <- training_data %>%
  mutate(
    cluster = factor(km3$cluster, levels = c("1", "2", "3")),
    w_c_ratio = water / cement,
    age_group = cut(
      age,
      breaks = c(-Inf, 7, 28, 90, Inf),
      labels = c("<= 7 days", "8-28 days", "29-90 days", "> 90 days")
    )
  )

# 3. Cluster-wise Recipe Profile Plot (Mean ingredient amounts across Clusters 1, 2, 3)
recipe_cols <- c(
  "cement",
  "blast_furnace_slag",
  "fly_ash",
  "water",
  "superplasticizer",
  "coarse_aggregate",
  "fine_aggregate"
)


recipe_means_long <- train_c3_plot %>%
  group_by(cluster) %>%
  summarise(across(all_of(recipe_cols), mean), .groups = "drop") %>%
  pivot_longer(cols = all_of(recipe_cols), names_to = "ingredient", values_to = "mean_value")


p_cw_recipe <- ggplot(recipe_means_long, aes(x = cluster, y = mean_value, fill = cluster)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  facet_wrap(~ ingredient, scales = "free_y", ncol = 4) +
  labs(
    title = "Cluster-Wise Mean Ingredient Amounts (k = 3, Train)",
    x = "Cluster",
    y = "Mean Value"
  ) +
  theme_minimal()
print(p_cw_recipe)



# 4. Cluster-wise Compressive Strength Boxplot
p_cw_strength <- ggplot(train_c3_plot, aes(x = cluster, y = .data[[target_col]], fill = cluster)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  labs(
    title = "Cluster-Wise Compressive Strength Distribution (k = 3, Train)",
    x = "Cluster",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()
print(p_cw_strength)



# 5. Cluster-wise Curing Age Boxplot
p_cw_age_box <- ggplot(train_c3_plot, aes(x = cluster, y = age, fill = cluster)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  labs(
    title = "Cluster-Wise Curing Age Distribution (k = 3, Train)",
    x = "Cluster",
    y = "Curing Age (days)"
  ) +
  theme_minimal()

print(p_cw_age_box)



# 6. Cluster-wise Strength vs. Water-to-Cement Ratio (Faceted by Cluster)
p_cw_wc <- ggplot(train_c3_plot, aes(x = w_c_ratio, y = .data[[target_col]])) +
  geom_point(alpha = 0.6, color = "#2b5c8f", size = 1.7) +
  facet_wrap(~ cluster, nrow = 1) +
  labs(
    title = "Cluster-Wise Strength vs. Water-to-Cement Ratio (k = 3, Train)",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()


print(p_cw_wc)



# 7. Cluster-wise Strength Across Curing Age Groups (Faceted by Cluster)
p_cw_age_grp <- ggplot(train_c3_plot, aes(x = age_group, y = .data[[target_col]], fill = age_group)) +
  geom_boxplot(alpha = 0.75, show.legend = FALSE) +
  facet_wrap(~ cluster, nrow = 1) +
  labs(
    title = "Cluster-Wise Strength by Curing Age Group (k = 3, Train)",
    x = "Curing Age Group",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(p_cw_age_grp)

# 8. Separate Plots for Each Cluster (Strength vs. Water-to-Cement Ratio, one cluster per plot)
for (cl in levels(train_c3_plot$cluster)) {
  sub_df <- filter(train_c3_plot, cluster == cl)
  p_single_cl <- ggplot(sub_df, aes(x = w_c_ratio, y = .data[[target_col]])) +
    geom_point(alpha = 0.65, color = "#1b9e77", size = 1.9) +
    labs(
      title = paste("Cluster", cl, ": Strength vs. Water-to-Cement Ratio (Train)"),
      x = "Water-to-Cement Ratio (water / cement)",
      y = "Compressive Strength (MPa)"
    ) +
    theme_minimal()
  print(p_single_cl)
}


##kkkkkkkkkkkkkkkkkkkkkkk

library(ggplot2)


library(dplyr)



target_col <- "concrete_compressive_strength"
feature_cols <- setdiff(names(training_data), target_col)


# 1. Scale training features only (no cluster labels or test data)
train_means <- sapply(training_data[, feature_cols], mean)

train_sds   <- sapply(training_data[, feature_cols], sd)
X_train_scaled <- scale(training_data[, feature_cols], center = train_means, scale = train_sds)


# 2. Fit K-Means with k = 2
set.seed(123)




km2 <- kmeans(X_train_scaled, centers = 2, nstart = 25)




# 3. Run PCA on scaled training features and project observations + k=2 centers
pca_res <- prcomp(X_train_scaled, center = FALSE, scale. = FALSE)
var_exp <- (pca_res$sdev^2) / sum(pca_res$sdev^2) * 100



pca_train_df <- data.frame(
  PC1 = pca_res$x[, 1],
  PC2 = pca_res$x[, 2],
  cluster = factor(km2$cluster, levels = c("1", "2"))
)


# Project K-Means cluster centers into PC1-PC2 space
centers_pca <- as.matrix(km2$centers) %*% pca_res$rotation[, 1:2]

centers_df <- data.frame(
  PC1 = centers_pca[, 1],
  PC2 = centers_pca[, 2],
  cluster = factor(c("1", "2"), levels = c("1", "2"))
)

# Optional: inspect PCA loadings & variance explained
print(round(var_exp[1:4], 2))

print(round(pca_res$rotation[, 1:2], 3))

# 4. Plot K-Means (k = 2) in PCA Space
p_pca_k2 <- ggplot(pca_train_df, aes(x = PC1, y = PC2, color = cluster)) +
  geom_point(alpha = 0.65, size = 1.9) +
  geom_point(
    data = centers_df,
    aes(x = PC1, y = PC2),
    color = "black",
    shape = 4,
    size = 4,
    stroke = 1.5,
    inherit.aes = FALSE
  ) +
  geom_text(
    data = centers_df,
    aes(x = PC1, y = PC2, label = paste("C", cluster, sep = "")),
    color = "black",
    vjust = -1.1,
    fontface = "bold",
    size = 3.8,
    inherit.aes = FALSE
  ) +
  labs(
    title = "K-Means Clustering (k = 2) in PCA Space (Train Split)",
    x = paste0("PC1 (", round(var_exp[1], 1), "% variance)"),
    y = paste0("PC2 (", round(var_exp[2], 1), "% variance)"),
    color = "Cluster"
  ) +
  theme_minimal()


print(p_pca_k2)


##33 orderrrrr


library(ggplot2)
library(dplyr)

library(tidyr)


target_col <- "concrete_compressive_strength"
scatter_color <- "#2b5c8f"


# Prepare training data only (no clusters)
train_biv <- training_data %>%
  mutate(
    w_c_ratio = water / cement,
    w_c_bin = cut(
      w_c_ratio,
      breaks = c(-Inf, 0.50, 0.70, 0.90, Inf),
      labels = c("<= 0.50", "0.51 - 0.70", "0.71 - 0.90", "> 0.90")
    ),
    age_group = cut(
      age,
      breaks = c(-Inf, 7, 28, 90, Inf),
      labels = c("<= 7 days", "8-28 days", "29-90 days", "> 90 days")
    )
  )


# ---------------------------------------------------------
# Plot 1: Compressive Strength vs. Water-to-Cement Ratio
# ---------------------------------------------------------
plot_1 <- ggplot(train_biv, aes(x = w_c_ratio, y = .data[[target_col]])) +
  geom_point(color = scatter_color, alpha = 0.55, size = 1.8) +
  labs(
    title ="Compressive Strength vs. Water-to-Cement Ratio",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()
print(plot_1)


# ---------------------------------------------------------
# Plot 2: Compressive Strength Across Curing Age Groups (Boxplot)
# ---------------------------------------------------------
plot_2 <- ggplot(train_biv, aes(x = age_group, y = .data[[target_col]], fill = age_group)) +
  geom_boxplot(alpha = 0.8, show.legend = FALSE) +
  scale_fill_brewer(palette = "Set2") +
  labs(
    title = " Compressive Strength Across Curing Age Groups",
    x = "Curing Age Group",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()

print(plot_2)



# ---------------------------------------------------------
# Plot 3: Joint View - Water-to-Cement Ratio vs. Strength by Age Group
# ---------------------------------------------------------
plot_3 <- ggplot(train_biv, aes(x = w_c_ratio, y = .data[[target_col]])) +
  geom_point(color = scatter_color, alpha = 0.6, size = 1.7) +
  facet_wrap(~ age_group, nrow = 1) +
  labs(
    title = " Water-to-Cement Ratio vs. Strength by Curing Age Group",
    x = "Water-to-Cement Ratio (water / cement)",
    y = "Compressive Strength (MPa)"
  ) +
  theme_minimal()



print(plot_3)




# ---------------------------------------------------------
# Plot 4: Individual Mix Ingredients vs. Compressive Strength
# ---------------------------------------------------------
ingredient_cols <- c(
  "cement",
  "blast_furnace_slag",
  "fly_ash",
  "water",
  "superplasticizer",
  "coarse_aggregate",
  "fine_aggregate"
)

train_ing_long <- train_biv %>%
  select(all_of(ingredient_cols), all_of(target_col)) %>%
  pivot_longer(
    cols = all_of(ingredient_cols),
    names_to = "ingredient",
    values_to = "amount"
  )



for (ing_name in ingredient_cols) {
  sub_ing <- filter(train_ing_long, ingredient == ing_name)
  p_ing_single <- ggplot(sub_ing, aes(x = amount, y = .data[[target_col]])) +
    geom_point(color = "#1b9e77", alpha = 0.55, size = 1.8) +
    labs(
      title = paste("Compressive Strength vs.", ing_name),
      x = ing_name,
      y = "Compressive Strength (MPa)"
    ) +
    theme_minimal()
  print(p_ing_single)
}




# ---------------------------------------------------------
# Plot 5: Pearson Correlation Ranking Bar Chart
# ---------------------------------------------------------
cor_vars <- c(ingredient_cols, "age", "w_c_ratio")

cor_rank_df <- data.frame(
  variable = cor_vars,
  correlation = sapply(cor_vars, function(col_name) {
    cor(train_biv[[col_name]], train_biv[[target_col]], use = "complete.obs")
  })
) %>%
  mutate(
    abs_cor = abs(correlation),
    direction = ifelse(correlation >= 0, "Positive", "Negative"),
    variable = reorder(variable, abs_cor)
  )


plot_5 <- ggplot(cor_rank_df, aes(x = variable, y = correlation, fill = direction)) +
  geom_col(width = 0.65) +
  geom_text(
    aes(label = sprintf("%.2f", correlation)),
    hjust = ifelse(cor_rank_df$correlation >= 0, -0.15, 1.15),
    size = 3.3
  ) +
  coord_flip() +
  ylim(min(cor_rank_df$correlation) - 0.12, max(cor_rank_df$correlation) + 0.12) +
  labs(
    title = "Plot 5: Pearson Correlation with Compressive Strength (Train)",
    x = NULL,
    y = "Pearson Correlation (r)",
    fill = "Direction"
  ) +
  theme_minimal()


print(plot_5)



# ---------------------------------------------------------
# Plot 6: Joint Strength Heatmap (age_group vs. w_c_bin)
# ---------------------------------------------------------
joint_hm_df <- train_biv %>%
  group_by(age_group, w_c_bin, .drop = FALSE) %>%
  summarise(
    mean_strength = mean(.data[[target_col]], na.rm = TRUE),
    .groups = "drop"
  )


plot_6 <- ggplot(joint_hm_df, aes(x = w_c_bin, y = age_group, fill = mean_strength)) +
  geom_tile(color = "white", linewidth = 0.6) +
  geom_text(
    aes(label = ifelse(is.nan(mean_strength), "NA", sprintf("%.1f", mean_strength))),
    size = 3.5,
    color = "black"
  ) +
  scale_fill_gradient(
    low = "#edf8fb",
    high = "#005a32",
    na.value = "grey90",
    name = "Mean Strength\n(MPa)"
  ) +
  labs(
    title = " Mean Compressive Strength by Curing Age & Water-to-Cement Ratio",
    x = "Water-to-Cement Ratio Bin (water / cement)",
    y = "Curing Age Group"
  ) +
  theme_minimal() +
  theme(panel.grid = element_blank())

print(plot_6)



# ---------------------------------------------------------
# Plot 7: Correlation Matrix Heatmap
# ---------------------------------------------------------
all_num_cols <- c(ingredient_cols, "age", "w_c_ratio", target_col)



cor_mat <- cor(train_biv[, all_num_cols], use = "complete.obs")


cor_long <- as.data.frame(as.table(cor_mat))


names(cor_long) <- c("Var1", "Var2", "corr")


cor_long$Var1 <- factor(cor_long$Var1, levels = all_num_cols)

cor_long$Var2 <- factor(cor_long$Var2, levels = rev(all_num_cols))


plot_7 <- ggplot(cor_long, aes(x = Var1, y = Var2, fill = corr)) +
  geom_tile(color = "white", linewidth = 0.4) +
  geom_text(aes(label = sprintf("%.2f", corr)), size = 2.8, color = "black") +
  scale_fill_gradient2(
    low = "#2b5c8f",
    mid = "white",
    high = "#d95f02",
    midpoint = 0,
    limits = c(-1, 1),
    name = "Pearson r"
  ) +
  labs(
    title = "Correlation Matrix Heatmap ",
    x = NULL,
    y = NULL
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
    panel.grid = element_blank()
  )
print(plot_7)



# Install if needed: install.packages("car")
library(car)

# Install if needed: install.packages("car")
library(car)

# Install if needed: install.packages("car")
library(car)
library(dplyr)

# Create w_c_ratio on training_data to match your bivariate EDA setup
train_vif_df <- training_data %>%
  mutate(w_c_ratio = water / cement)

# Fit linear model on training split to inspect predictor VIFs
vif_model <- lm(
  concrete_compressive_strength ~ cement + blast_furnace_slag + fly_ash +
    water + superplasticizer + coarse_aggregate + fine_aggregate +
    age + w_c_ratio,
  data = train_vif_df
)

# Print VIF values sorted from highest to lowest
vif_vals <- vif(vif_model)
vif_table <- data.frame(
  variable = names(vif_vals),
  vif = round(as.numeric(vif_vals), 2)
)
vif_table <- vif_table[order(-vif_table$vif), ]
print(vif_table, row.names = FALSE)


# 1. Parametric & non-parametric tests on held-out target (compressive strength)
anova_res <- aov(concrete_compressive_strength ~ cluster, data = training_clustered)
print(summary(anova_res))

kruskal_res <- kruskal.test(concrete_compressive_strength ~ cluster, data = training_clustered)
print(kruskal_res)

# 2. Effect size (Eta-squared: proportion of strength variance explained by cluster)
ss_table <- summary(anova_res)[[1]]
eta_sq <- ss_table["cluster", "Sum Sq"] / sum(ss_table[, "Sum Sq"])
cat("Eta-squared (strength variance explained by clusters):", round(eta_sq, 3), "\n")

# 1. One-Way ANOVA (parametric test of mean compressive strength across the 6 clusters)
anova_6 <- aov(concrete_compressive_strength ~ cluster, data = training_clustered_6)
print(summary(anova_6))

# 2. Kruskal-Wallis Test (non-parametric alternative if strength is skewed/non-normal)
kruskal_6 <- kruskal.test(concrete_compressive_strength ~ cluster, data = training_clustered_6)
print(kruskal_6)

# 3. Effect Size (Eta-squared: proportion of strength variance explained by the 6 clusters)
ss_6 <- summary(anova_6)[[1]]
eta_sq_6 <- ss_6["cluster", "Sum Sq"] / sum(ss_6[, "Sum Sq"])
cat("Eta-squared (proportion of strength variance explained):", round(eta_sq_6, 3), "\n")

# 4. Pairwise post-hoc comparisons (check which specific pairs of the 6 clusters actually differ)
print(TukeyHSD(anova_6))
 

library(cluster)

# 1. Silhouette Width per cluster and overall (using your already-run km_fit_6 & X_train_scaled)
sil_6 <- silhouette(km_fit_6$cluster, dist(X_train_scaled))
print(summary(sil_6))

# 2. Gap Statistic (compares within-cluster dispersion against uniform random noise)
# If Gap(k) does not clearly peak at k = 6, data lacks strong natural cluster structure
set.seed(123)
gap_res <- clusGap(X_train_scaled, FUN = kmeans, nstart = 25, K.max = 8, B = 50)
print(gap_res, method = "firstmax")
# Install if needed: install.packages("car")
library(car)

# Fit linear model on training_data excluding w_c_ratio
vif_model_no_wc <- lm(
  concrete_compressive_strength ~ cement + blast_furnace_slag + fly_ash +
    water + superplasticizer + coarse_aggregate + fine_aggregate + age,
  data = training_data
)

# Extract and sort VIF values from highest to lowest
vif_vals_no_wc <- vif(vif_model_no_wc)
vif_table_no_wc <- data.frame(
  variable = names(vif_vals_no_wc),
  vif = round(as.numeric(vif_vals_no_wc), 2)
)
vif_table_no_wc <- vif_table_no_wc[order(-vif_table_no_wc$vif), ]
print(vif_table_no_wc, row.names = FALSE)



# Install if needed: install.packages("car")
library(car)
library(dplyr)

# Create w_c_ratio on training_data
train_vif_wc <- training_data %>%
  mutate(w_c_ratio = water / cement)

# Fit linear model using w_c_ratio while excluding raw cement and water
vif_model_wc_only <- lm(
  concrete_compressive_strength ~ blast_furnace_slag + fly_ash +
    superplasticizer + coarse_aggregate + fine_aggregate +
    age + w_c_ratio,
  data = train_vif_wc
)

# Extract and sort VIF values from highest to lowest
vif_vals_wc_only <- vif(vif_model_wc_only)
vif_table_wc_only <- data.frame(
  variable = names(vif_vals_wc_only),
  vif = round(as.numeric(vif_vals_wc_only), 2)
)
vif_table_wc_only <- vif_table_wc_only[order(-vif_table_wc_only$vif), ]
print(vif_table_wc_only, row.names = FALSE)


# Install if needed: install.packages("car")
library(car)
library(dplyr)

# Create w_c_ratio on training_data
train_vif_water_wc <- training_data %>%
  mutate(w_c_ratio = water / cement)

# Fit linear model excluding raw cement, keeping water and w_c_ratio
vif_model_no_cement <- lm(
  concrete_compressive_strength ~ blast_furnace_slag + fly_ash +
    water + superplasticizer + coarse_aggregate + fine_aggregate +
    age + w_c_ratio,
  data = train_vif_water_wc
)

# Extract and sort VIF values from highest to lowest
vif_vals_no_cement <- vif(vif_model_no_cement)
vif_table_no_cement <- data.frame(
  variable = names(vif_vals_no_cement),
  vif = round(as.numeric(vif_vals_no_cement), 2)
)
vif_table_no_cement <- vif_table_no_cement[order(-vif_table_no_cement$vif), ]
print(vif_table_no_cement, row.names = FALSE)





# Install if needed: install.packages("isotree")
install.packages("isotree")

library(isotree)
library(dplyr)
library(ggplot2)

# 1. Prepare predictor matrix (include w_c_ratio, exclude target variable)
train_iso_df <- training_data %>%
  mutate(w_c_ratio = water / cement)

test_iso_df <- testing_data %>%
  mutate(w_c_ratio = water / cement)

iso_cols <- c(
  "cement", "blast_furnace_slag", "fly_ash",
  "water", "superplasticizer", "coarse_aggregate",
  "fine_aggregate", "age", "w_c_ratio"
)

X_train_iso <- train_iso_df[, iso_cols]
X_test_iso  <- test_iso_df[, iso_cols]

# 2. Fit Isolation Forest on training predictors only
set.seed(123)
iso_model <- isolation.forest(
  data = X_train_iso,
  ntrees = 200,
  sample_size = min(256, nrow(X_train_iso)),
  ndim = 1,          # Standard axis-parallel splits (increase to 2 for oblique splits)
  seed = 123
)

# 3. Compute anomaly scores (scores closer to 1.0 indicate stronger outliers)
train_iso_df$anomaly_score <- predict(iso_model, X_train_iso, type = "score")
test_iso_df$anomaly_score  <- predict(iso_model, X_test_iso,  type = "score")

# 4. Flag top 5% most isolated mixes using training 95th percentile cutoff
threshold_95 <- quantile(train_iso_df$anomaly_score, probs = 0.95)

train_iso_df$is_outlier <- train_iso_df$anomaly_score > threshold_95
test_iso_df$is_outlier  <- test_iso_df$anomaly_score > threshold_95

cat("Anomaly Score Threshold (95th percentile):", round(threshold_95, 4), "\n")
cat("Training outliers flagged:", sum(train_iso_df$is_outlier), "of", nrow(train_iso_df), "\n")
cat("Testing outliers flagged:", sum(test_iso_df$is_outlier), "of", nrow(test_iso_df), "\n")

# 5. Inspect the top 10 most extreme multivariate mixes in training data
top_outliers <- train_iso_df %>%
  filter(is_outlier) %>%
  arrange(desc(anomaly_score)) %>%
  select(all_of(iso_cols), concrete_compressive_strength, anomaly_score)

print(head(top_outliers, 10))






library(dplyr)
library(cluster)
library(ggplot2)

target_col <- "concrete_compressive_strength"

# 1. Create w_c_ratio on both training and testing splits BEFORE clustering
train_clust_prep <- training_data %>%
  mutate(w_c_ratio = water / cement)

test_clust_prep <- testing_data %>%
  mutate(w_c_ratio = water / cement)

# 2. Define clustering features (all predictors including w_c_ratio, excluding target)
cluster_cols <- setdiff(names(train_clust_prep), target_col)

X_train_raw <- train_clust_prep[, cluster_cols]
X_test_raw  <- test_clust_prep[, cluster_cols]

# 3. Standardize using ONLY training mean and SD
train_means <- sapply(X_train_raw, mean)
train_sds   <- sapply(X_train_raw, sd)

X_train_scaled <- scale(X_train_raw, center = train_means, scale = train_sds)
X_test_scaled  <- scale(X_test_raw,  center = train_means, scale = train_sds)

# 4. Evaluate k = 2 to 6 on training data (Within-Cluster SS & Silhouette)
set.seed(123)
k_results <- data.frame(
  k = 2:6,
  tot_withinss = NA_real_,
  avg_silhouette = NA_real_
)

for (i in seq_along(k_results$k)) {
  k_val <- k_results$k[i]
  km_tmp <- kmeans(X_train_scaled, centers = k_val, nstart = 25, iter.max = 50)
  sil_tmp <- silhouette(km_tmp$cluster, dist(X_train_scaled))
  k_results$tot_withinss[i] <- km_tmp$tot.withinss
  k_results$avg_silhouette[i] <- mean(sil_tmp[, 3])
}

print(k_results)

# 5. Fit final K-Means model (adjust chosen_k as needed, e.g., k = 6)
chosen_k <- 6
set.seed(123)
km_fit <- kmeans(X_train_scaled, centers = chosen_k, nstart = 25, iter.max = 50)

# Assign test observations to nearest training centroid
assign_clusters <- function(X_scaled_new, centers) {
  apply(X_scaled_new, 1, function(x_row) {
    sq_dists <- rowSums(sweep(centers, 2, x_row, "-")^2)
    which.min(sq_dists)
  })
}

cluster_levels <- as.character(seq_len(chosen_k))

training_clustered <- train_clust_prep %>%
  mutate(cluster = factor(km_fit$cluster, levels = cluster_levels))

testing_clustered <- test_clust_prep %>%
  mutate(cluster = factor(assign_clusters(X_test_scaled, km_fit$centers), levels = cluster_levels))

# 6. Diagnostic check: Silhouette & ANOVA on held-out compressive strength
sil_final <- silhouette(km_fit$cluster, dist(X_train_scaled))
cat("\nOverall Average Silhouette Width:", round(mean(sil_final[, 3]), 3), "\n")

anova_check <- aov(concrete_compressive_strength ~ cluster, data = training_clustered)
print(summary(anova_check))

ss_vals <- summary(anova_check)[[1]]
eta_sq <- ss_vals["cluster", "Sum Sq"] / sum(ss_vals[, "Sum Sq"])
cat("Eta-squared (strength variance explained):", round(eta_sq, 3), "\n")




library(ggplot2)
library(dplyr)

# 1. Fit PCA on scaled training features only (already standardized with train_means & train_sds)
pca_model <- prcomp(X_train_scaled, center = FALSE, scale. = FALSE)
var_exp <- round(100 * (pca_model$sdev^2) / sum(pca_model$sdev^2), 1)

# 2. Project training observations into PC1 - PC2
train_pca_df <- data.frame(
  PC1 = pca_model$x[, 1],
  PC2 = pca_model$x[, 2],
  cluster = training_clustered$cluster,
  split = "Train"
)

# 3. Project testing observations using training rotation matrix
test_scores <- as.matrix(X_test_scaled) %*% pca_model$rotation[, 1:2]
test_pca_df <- data.frame(
  PC1 = test_scores[, 1],
  PC2 = test_scores[, 2],
  cluster = testing_clustered$cluster,
  split = "Test"
)

# 4. Project cluster centroids into PC1 - PC2
centers_pca <- as.matrix(km_fit$centers) %*% pca_model$rotation[, 1:2]
centers_pca_df <- data.frame(
  PC1 = centers_pca[, 1],
  PC2 = centers_pca[, 2],
  cluster = factor(levels(training_clustered$cluster), levels = levels(training_clustered$cluster))
)

# 5. Combine Train and Test and plot
pca_both_df <- bind_rows(train_pca_df, test_pca_df)

p_pca_clusters <- ggplot(pca_both_df, aes(x = PC1, y = PC2, color = cluster)) +
  geom_point(alpha = 0.65, size = 1.9) +
  geom_point(
    data = centers_pca_df,
    aes(x = PC1, y = PC2),
    color = "black",
    shape = 4,
    size = 4,
    stroke = 1.5,
    inherit.aes = FALSE
  ) +
  geom_text(
    data = centers_pca_df,
    aes(x = PC1, y = PC2, label = paste0("C", cluster)),
    color = "black",
    vjust = -1.1,
    fontface = "bold",
    size = 3.5,
    inherit.aes = FALSE
  ) +
  facet_wrap(~ split) +
  labs(
    title = paste0("K-Means (k = ", chosen_k, ") Clusters in PCA Space (Including w_c_ratio)"),
    x = paste0("PC1 (", var_exp[1], "% variance)"),
    y = paste0("PC2 (", var_exp[2], "% variance)"),
    color = "Cluster"
  ) +
  theme_minimal()

print(p_pca_clusters)



# Install if needed: install.packages("plotly")
library(plotly)
install.packages("plotly")
library(dplyr)

# ---------------------------------------------------------
# Option A: 3D PCA Space with K-Means Clusters (Train)
# ---------------------------------------------------------
# Uses X_train_scaled and training_clustered from your post-w/c-ratio clustering code
pca_3d <- prcomp(X_train_scaled, center = FALSE, scale. = FALSE)
var_3d <- round(100 * (pca_3d$sdev^2) / sum(pca_3d$sdev^2), 1)

pca_3d_df <- data.frame(
  PC1 = pca_3d$x[, 1],
  PC2 = pca_3d$x[, 2],
  PC3 = pca_3d$x[, 3],
  cluster = training_clustered$cluster,
  strength = training_clustered$concrete_compressive_strength
)

# Project cluster centroids into 3D PCA space
centers_3d <- as.matrix(km_fit$centers) %*% pca_3d$rotation[, 1:3]
centers_3d_df <- data.frame(
  PC1 = centers_3d[, 1],
  PC2 = centers_3d[, 2],
  PC3 = centers_3d[, 3],
  cluster = levels(training_clustered$cluster)
)

fig_3d_pca <- plot_ly() %>%
  add_markers(
    data = pca_3d_df,
    x = ~PC1, y = ~PC2, z = ~PC3,
    color = ~cluster,
    marker = list(size = 4, opacity = 0.75),
    text = ~paste0("Cluster: ", cluster, "<br>Strength: ", round(strength, 1), " MPa"),
    hoverinfo = "text"
  ) %>%
  add_markers(
    data = centers_3d_df,
    x = ~PC1, y = ~PC2, z = ~PC3,
    marker = list(size = 9, symbol = "diamond", color = "black"),
    name = "Centroids"
  ) %>%
  layout(
    title = "3D PCA Projection of Mixes & Clusters (Train)",
    scene = list(
      xaxis = list(title = paste0("PC1 (", var_3d[1], "%)")),
      yaxis = list(title = paste0("PC2 (", var_3d[2], "%)")),
      zaxis = list(title = paste0("PC3 (", var_3d[3], "%)"))
    )
  )

fig_3d_pca

# ---------------------------------------------------------
# Option B: 3D Strength Surface (W/C Ratio x Age -> Strength)
# ---------------------------------------------------------
train_surf <- training_data %>%
  mutate(w_c_ratio = water / cement) %>%
  filter(!is.na(w_c_ratio), is.finite(w_c_ratio), age > 0)

# Fit smooth LOESS surface on training data to visualize 3D shape
loess_3d <- loess(
  concrete_compressive_strength ~ w_c_ratio + age,
  data = train_surf,
  span = 0.5
)

wc_seq  <- seq(quantile(train_surf$w_c_ratio, 0.02), quantile(train_surf$w_c_ratio, 0.98), length.out = 35)
age_seq <- seq(quantile(train_surf$age, 0.02), quantile(train_surf$age, 0.98), length.out = 35)
grid_3d <- expand.grid(w_c_ratio = wc_seq, age = age_seq)

pred_z <- predict(loess_3d, newdata = grid_3d)
z_mat  <- matrix(pred_z, nrow = length(wc_seq), ncol = length(age_seq))

fig_3d_surf <- plot_ly(x = ~wc_seq, y = ~age_seq, z = ~t(z_mat)) %>%
  add_surface(colorbar = list(title = "Strength\n(MPa)")) %>%
  layout(
    title = "3D Response Surface: W/C Ratio & Curing Age vs. Strength",
    scene = list(
      xaxis = list(title = "W/C Ratio"),
      yaxis = list(title = "Curing Age (days)"),
      zaxis = list(title = "Strength (MPa)")
    )
  )

fig_3d_surf



library(plotly)
library(dplyr)

train_surf <- training_data %>%
  mutate(w_c_ratio = water / cement) %>%
  filter(!is.na(w_c_ratio), is.finite(w_c_ratio), age > 0)

loess_3d <- loess(
  concrete_compressive_strength ~ w_c_ratio + age,
  data = train_surf,
  span = 0.5
)

wc_seq  <- seq(quantile(train_surf$w_c_ratio, 0.02), quantile(train_surf$w_c_ratio, 0.98), length.out = 35)
age_seq <- seq(quantile(train_surf$age, 0.02), quantile(train_surf$age, 0.98), length.out = 35)
grid_3d <- expand.grid(w_c_ratio = wc_seq, age = age_seq)

pred_z <- predict(loess_3d, newdata = grid_3d)
z_mat  <- matrix(pred_z, nrow = length(wc_seq), ncol = length(age_seq))

fig_3d_surf <- plotly::plot_ly(x = ~wc_seq, y = ~age_seq, z = ~t(z_mat)) %>%
  plotly::add_surface(colorbar = list(title = "Strength\n(MPa)")) %>%
  plotly::layout(
    title = "3D Response Surface: W/C Ratio & Curing Age vs. Strength",
    scene = list(
      xaxis = list(title = "W/C Ratio"),
      yaxis = list(title = "Curing Age (days)"),
      zaxis = list(title = "Strength (MPa)")
    )
  )

fig_3d_surf






library(dplyr)
library(cluster)
library(ggplot2)

target_col <- "concrete_compressive_strength"

# 1. Create w_c_ratio on both train and test splits first
train_k2_prep <- training_data %>%
  mutate(w_c_ratio = water / cement)

test_k2_prep <- testing_data %>%
  mutate(w_c_ratio = water / cement)

# 2. Select clustering predictors (include w_c_ratio, exclude target)
cluster_cols <- setdiff(names(train_k2_prep), target_col)

X_train_raw <- train_k2_prep[, cluster_cols]
X_test_raw  <- test_k2_prep[, cluster_cols]

# 3. Standardize using ONLY training mean and SD
train_means <- sapply(X_train_raw, mean)
train_sds   <- sapply(X_train_raw, sd)

X_train_scaled <- scale(X_train_raw, center = train_means, scale = train_sds)
X_test_scaled  <- scale(X_test_raw,  center = train_means, scale = train_sds)

# 4. Fit K-Means with k = 2 on training data
chosen_k <- 2
set.seed(123)
km_fit_k2 <- kmeans(X_train_scaled, centers = chosen_k, nstart = 25, iter.max = 50)

# Assign test set observations to nearest training centroid
assign_clusters <- function(X_scaled_new, centers) {
  apply(X_scaled_new, 1, function(x_row) {
    sq_dists <- rowSums(sweep(centers, 2, x_row, "-")^2)
    which.min(sq_dists)
  })
}

cluster_levels_k2 <- c("1", "2")
train_clusters_k2 <- factor(km_fit_k2$cluster, levels = cluster_levels_k2)
test_clusters_k2  <- factor(assign_clusters(X_test_scaled, km_fit_k2$centers), levels = cluster_levels_k2)

# 5. Fit PCA on scaled training data only and project Train, Test, and Centroids
pca_k2 <- prcomp(X_train_scaled, center = FALSE, scale. = FALSE)
var_exp_k2 <- round(100 * (pca_k2$sdev^2) / sum(pca_k2$sdev^2), 1)

train_pca_k2 <- data.frame(
  PC1 = pca_k2$x[, 1],
  PC2 = pca_k2$x[, 2],
  cluster = train_clusters_k2,
  split = "Train"
)

test_scores_k2 <- as.matrix(X_test_scaled) %*% pca_k2$rotation[, 1:2]
test_pca_k2 <- data.frame(
  PC1 = test_scores_k2[, 1],
  PC2 = test_scores_k2[, 2],
  cluster = test_clusters_k2,
  split = "Test"
)

centers_pca_k2 <- as.matrix(km_fit_k2$centers) %*% pca_k2$rotation[, 1:2]
centers_df_k2 <- data.frame(
  PC1 = centers_pca_k2[, 1],
  PC2 = centers_pca_k2[, 2],
  cluster = factor(cluster_levels_k2, levels = cluster_levels_k2)
)

pca_both_k2 <- bind_rows(train_pca_k2, test_pca_k2)

p_pca_k2 <- ggplot(pca_both_k2, aes(x = PC1, y = PC2, color = cluster)) +
  geom_point(alpha = 0.65, size = 1.9) +
  geom_point(
    data = centers_df_k2,
    aes(x = PC1, y = PC2),
    color = "black",
    shape = 4,
    size = 4,
    stroke = 1.5,
    inherit.aes = FALSE
  ) +
  geom_text(
    data = centers_df_k2,
    aes(x = PC1, y = PC2, label = paste0("C", cluster)),
    color = "black",
    vjust = -1.1,
    fontface = "bold",
    size = 3.5,
    inherit.aes = FALSE
  ) +
  facet_wrap(~ split) +
  labs(
    title = "K-Means (k = 2) Clusters in PCA Space (Including w_c_ratio)",
    x = paste0("PC1 (", var_exp_k2[1], "% variance)"),
    y = paste0("PC2 (", var_exp_k2[2], "% variance)"),
    color = "Cluster"
  ) +
  theme_minimal()

print(p_pca_k2)


library(ggplot2)
library(dplyr)

target_col <- "concrete_compressive_strength"

# 1. Create w_c_ratio on training_data
train_hm_updated <- training_data %>%
  mutate(w_c_ratio = water / cement)

# 2. Define variables excluding raw 'cement' and 'water' (keeping w_c_ratio)
hm_cols <- c(
  "blast_furnace_slag",
  "fly_ash",
  "superplasticizer",
  "coarse_aggregate",
  "fine_aggregate",
  "age",
  "w_c_ratio",
  target_col
)

# 3. Compute correlation matrix and reshape for ggplot2
cor_mat <- cor(train_hm_updated[, hm_cols], use = "complete.obs")
cor_long <- as.data.frame(as.table(cor_mat))
names(cor_long) <- c("Var1", "Var2", "corr")

cor_long$Var1 <- factor(cor_long$Var1, levels = hm_cols)
cor_long$Var2 <- factor(cor_long$Var2, levels = rev(hm_cols))

# 4. Plot updated Correlation Matrix Heatmap
plot_7_no_cem_water <- ggplot(cor_long, aes(x = Var1, y = Var2, fill = corr)) +
  geom_tile(color = "white", linewidth = 0.4) +
  geom_text(aes(label = sprintf("%.2f", corr)), size = 3.0, color = "black") +
  scale_fill_gradient2(
    low = "#2b5c8f",
    mid = "white",
    high = "#d95f02",
    midpoint = 0,
    limits = c(-1, 1),
    name = "Pearson r"
  ) +
  labs(
    title = "Correlation Heatmap",
    x = NULL,
    y = NULL
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
    panel.grid = element_blank()
  )

print(plot_7_no_cem_water)



# Install if needed: install.packages("car")
library(car)
library(dplyr)

# 1. Create w_c_ratio on training_data
train_vif_ratio <- training_data %>%
  mutate(w_c_ratio = water / cement)

# 2. Fit linear model excluding raw 'cement' and 'water' (keeping w_c_ratio)
vif_model_ratio_only <- lm(
  concrete_compressive_strength ~ blast_furnace_slag + fly_ash +
    superplasticizer + coarse_aggregate + fine_aggregate +
    age + w_c_ratio,
  data = train_vif_ratio
)

# 3. Extract and print VIF values sorted from highest to lowest
vif_vals <- vif(vif_model_ratio_only)
vif_table_ratio_only <- data.frame(
  variable = names(vif_vals),
  vif = round(as.numeric(vif_vals), 2)
)
vif_table_ratio_only <- vif_table_ratio_only[order(-vif_table_ratio_only$vif), ]
print(vif_table_ratio_only, row.names = FALSE)




# Install if needed: install.packages("isotree")
library(isotree)
library(dplyr)
library(ggplot2)

target_col <- "concrete_compressive_strength"

# 1. Engineer w_c_ratio on train and test splits
train_iso_clean <- training_data %>%
  mutate(w_c_ratio = water / cement)

test_iso_clean <- testing_data %>%
  mutate(w_c_ratio = water / cement)

# 2. Use VIF-clean predictors (no raw cement/water, no target)
iso_predictors <- c(
  "blast_furnace_slag",
  "fly_ash",
  "superplasticizer",
  "coarse_aggregate",
  "fine_aggregate",
  "age",
  "w_c_ratio"
)

X_train_iso <- train_iso_clean[, iso_predictors]
X_test_iso  <- test_iso_clean[, iso_predictors]

# 3. Fit Isolation Forest on training predictors only
set.seed(123)
iso_fit <- isolation.forest(
  data = X_train_iso,
  ntrees = 200,
  sample_size = min(256, nrow(X_train_iso)),
  ndim = 1,
  seed = 123
)

# 4. Score train and test sets (higher score = more isolated / anomalous)
train_iso_clean$anomaly_score <- predict(iso_fit, X_train_iso, type = "score")
test_iso_clean$anomaly_score  <- predict(iso_fit, X_test_iso,  type = "score")

# 5. Apply 5% contamination threshold (95th percentile of training scores)
iso_cutoff <- quantile(train_iso_clean$anomaly_score, probs = 0.95)

train_iso_clean$is_outlier <- train_iso_clean$anomaly_score > iso_cutoff
test_iso_clean$is_outlier  <- test_iso_clean$anomaly_score > iso_cutoff

cat("95th Percentile Cutoff:", round(iso_cutoff, 4), "\n")
cat("Flagged Train Outliers:", sum(train_iso_clean$is_outlier), "of", nrow(train_iso_clean), "\n")
cat("Flagged Test Outliers: ", sum(test_iso_clean$is_outlier),  "of", nrow(test_iso_clean),  "\n")

# 6. Inspect top 10 most anomalous training observations
top_outliers <- train_iso_clean %>%
  filter(is_outlier) %>%
  arrange(desc(anomaly_score)) %>%
  select(all_of(iso_predictors), all_of(target_col), anomaly_score)

print(head(top_outliers, 10))

# 7. Plot anomaly score distribution with 95% threshold line
ggplot(train_iso_clean, aes(x = anomaly_score)) +
  geom_histogram(bins = 30, fill = "#2b5c8f", color = "white", alpha = 0.85) +
  geom_vline(xintercept = iso_cutoff, color = "#d95f02", linetype = "dashed", linewidth = 1) +
  annotate(
    "text",
    x = iso_cutoff,
    y = Inf,
    label = paste0("Top 5% Cutoff (", round(iso_cutoff, 3), ")"),
    hjust = -0.1,
    vjust = 2,
    color = "#d95f02",
    fontface = "bold"
  ) +
  labs(
    title = "Isolation Forest Anomaly Scores (Train, VIF-Clean Predictors)",
    x = "Anomaly Score",
    y = "Count"
  ) +
  theme_minimal()

