
install.packages( "isotree")
install.packages( "tidyr")

# Load libraries
library(ggplot2)
library(dplyr)
library(isotree)
library(tidyr)

# Load original dataset
setwd("E:/3rd yer stat hons sem2/ML/EDA project 1/archive (2)")
df <- read.csv("concrete_data.csv")

# Check dataset
dim(df)
head(df)
str(df)

# Original number of observations
cat("Original observations:", nrow(df), "\n")

# Count duplicates
duplicate_count <- sum(duplicated(df))

cat("Duplicate records:", duplicate_count, "\n")

# Remove duplicate records
df <- df[!duplicated(df), ]

cat("Observations after duplicate removal:", nrow(df), "\n")

# Check missing values
colSums(is.na(df))

# Check non-finite values
sapply(df, function(x) {
  if(is.numeric(x)) sum(!is.finite(x)) else NA
})

# Negative values
sapply(df, function(x) {
  if(is.numeric(x)) sum(x < 0, na.rm = TRUE) else NA
})

# Zero values
sapply(df, function(x) {
  if(is.numeric(x)) sum(x == 0, na.rm = TRUE) else NA
})


iqr_results <- data.frame()

for (col in names(df)) {
  
  Q1 <- quantile(df[[col]], 0.25)
  Q3 <- quantile(df[[col]], 0.75)
  
  IQR_value <- Q3 - Q1
  
  lower <- Q1 - 1.5 * IQR_value
  upper <- Q3 + 1.5 * IQR_value
  
  count <- sum(df[[col]] < lower | df[[col]] > upper)
  
  percentage <- (count / nrow(df)) * 100
  
  iqr_results <- rbind(iqr_results, data.frame(
    Variable = col,
    Lower_Bound = lower,
    Upper_Bound = upper,
    Outlier_Count = count,
    Percentage = round(percentage, 2)
  ))
}

print(iqr_results)
sum(iqr_results$Outlier_Count)


library(isotree)

# Scale the data
scaled_data <- scale(df)

# Build the Isolation Forest model
set.seed(42)

iso_model <- isolation.forest(
  scaled_data,
  ntrees = 500,
  sample_size = 256
)

# Calculate anomaly scores
anomaly_scores <- predict(
  iso_model,
  scaled_data,
  type = "score"
)

# Set the outlier percentage
outlier_percentage <- 4.88

number_of_outliers <- round(nrow(df) * outlier_percentage / 100)

# Identify observations with the highest anomaly scores
outlier_indices <- order(anomaly_scores, decreasing = TRUE)[
  seq_len(number_of_outliers)
]

# Assign outlier status
df$Isolation_Forest_Status <- "Normal"
df$Isolation_Forest_Status[outlier_indices] <- "Outlier"

# Display results
table(df$Isolation_Forest_Status)

# Create new feature
df$water_cement_ratio <- df$water / df$cement

# Remove original variables
df <- df %>%
  select(-water, -cement)

# Check updated dataset
dim(df)
head(df)

# Summary of new feature
summary(df$water_cement_ratio)

# Check invalid ratios
sum(!is.finite(df$water_cement_ratio))

# Remove diagnostic label from modelling variables
model_data <- df %>%
  select(-Isolation_Forest_Status)

# Reproducible random split
set.seed(123)

train_index <- sample(
  seq_len(nrow(model_data)),
  size = floor(0.8 * nrow(model_data))
)

train_data <- model_data[train_index, ]
test_data <- model_data[-train_index, ]

cat("Training observations:", nrow(train_data), "\n")
cat("Testing observations:", nrow(test_data), "\n")


library(ggplot2)

for (col in names(train_data)) {
  
  p <- ggplot(train_data, aes(x = .data[[col]])) +
    geom_histogram(
      aes(y = after_stat(density)),
      bins = 30,
      fill = "skyblue",
      color = "black"
    ) +
    geom_density(color = "skyblue", linewidth = 1) +
    labs(
      title = paste("Distribution of", col),
      x = col,
      y = "Density"
    ) +
    theme_minimal()
  
  print(p)
  
  readline(prompt = "Press Enter to see the next plot...")
}

library(ggplot2)

for (col in names(train_data)) {
  
  p <- ggplot(train_data, aes(y = .data[[col]])) +
    geom_boxplot(
      fill = "darkblue",
      color = "black",
      median.colour = "blue"
    ) +
    labs(
      title = paste("Boxplot of", col),
      x = "",
      y = col
    ) +
    theme_minimal()
  
  print(p)
  
  readline(prompt = "Press Enter to see the next boxplot...")
}

