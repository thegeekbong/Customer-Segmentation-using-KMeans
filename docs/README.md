# Customer Segmentation on AWS SageMaker - RFM + K-Means

> Segmented 4,338 customers of a UK online retailer into four actionable groups using RFM features and K-Means. 16.5% of customers generate 65% of revenue -  and the standard tutorial treatment of this dataset discards most of them as statistical outliers.

This project is a primer on learning to code, from scratch and using Scikit Learn utility, K - Means (Lloyd's) algorithm. 

In this, I first attempt to code Lloyd's algorithm from scratch and then carry out Scikit Learn's implementation to compare the inferences between the both. Additionally, at the end, the project also comprises analysis using the AWS SageMaker's implementation of KMeans which is compared with the sklearn implementation. 

In this case study - I am trying to implement segmenting customers on the basis of Recency, Frequency and Monetary parameters from the given data. 

The data is the [**Online Retail**](https://archive.ics.uci.edu/dataset/352/online+retail) dataset from UCI Machine Learning Repository. 

      [+] D. Chen. "Online Retail," UCI Machine Learning Repository, 2015. [Online]. Available: https://doi.org/10.24432/C5BW33.

Out of the unique 4,338 customers -
* `716` customers came into **Champion** segment which consisted about 16.5% of customers and 65% of revenue. 
* `1173` customers were identified to be **Loyal but at-risk** - these customers are loyal and purchasing from the online gift retailer, however, not as much as the *Champions*. They are at risk of churning. 
* `837` customers are **New** customers - they have the second best recency and they bought recently but have only one or two orders. These customers are in need of better offers so they comeback. 
* The last set consisting of `1612` customers that are **dormant**, these are the customers who haven't purchased in a long time. 

## Results

| Segment |  No. of Customers | Avg. Recency | Avg. Frequency | Avg. Monetary | Total Revenue | Revenue share %  | Recommended Action |
| ------- | ------------- | ----------- | ------------- | ------------ | ------------- | ---- | ---- |                                               
|**Champions**  |       716     |    12 days       |    13.7     |   8074.3   |   5781175.1        |     64.9 %  | Sustain these customers as per their need
| **Loyal/At-Risks** |      1173      |   71 days       |     4.1    |    1802.8   |   2114718.4         |    23.7 %  | Needs attention or might churn, add interactive offers.
| **New/Promising**         |        837     |    18 days     |      2.1    |     551.8  |     461873.0        |      5.2 %  | Provide new and better offers to sustain
| **Dormant** |       1612     |   182 days       |     1.3    |     343.5   |    553641.5         |     6.2 %  | Could be lost, not much attention.

## Considerations

Considerations that I took while working on this case study - 

- **Frequency counts orders**. The `Frequency` metrics was calculated using the distinct "orders" instead of number of lines. Counting via lines caused a 73x overstatement for one customer. If the number of lines were to be used - Customer 12349 (1 order, 73 items) outranks Customer 12348 (4 orders, 31 items) on "frequency"; the error varies per customer from 1x to 73x, so, it doesn't just add noise, it rearranges the customers' segment.
- **Cancellations and refunds were removed.** Invoice numbers starting with `C` carried negative quantities, so Monetary became "money received minus refunds" while Frequency still counted the cancellation as a purchase. I removed around 8905 such rows, plus some 40 with non-positive price.
- **IQR trimming deletes the customers you're looking for.** IQR fences excluded around 427 customers (9.8%) who generated **61.1% of revenue** - they're wholesalers and not outliers or errors. I log-transformed reducing the Monetary skew from 19.32 -> 0.39, kept all 4,338 customers, and they became the *Champions* segment. 

## Approach

```mermaid
flowchart LR
    A["Online Retail CSV<br/>541,909 rows"] --> B[("S3 raw/")]
    B --> C["SKLearnProcessor<br/>rfm_processing.py"]
    C --> D[("S3 processed/<br/>rfm.csv · rfm_scaled.csv · scaler.joblib")]
    D --> E["sklearn KMeans<br/>K selection: elbow + silhouette"]
    D --> F["SageMaker built-in KMeans<br/>RecordIO-protobuf"]
    F --> G[("S3 model/<br/>model.tar.gz")]
    G --> H["Real-time endpoint"]
    E --> I["4 segments:<br/>Champions · At-risk · New · Dormant"]
    H --> I
```

1. Data uploaded in `/data` folder and then loaded onto Pandas data frame - confirmed having 541,909 rows. 

2. Then uploaded to S3 bucket, with prefix `raw/`. 

3. Created `rfm_processing.py` - that can be called and used as a single executable file for feature engineering. 

4. Used the executable for feature engineering and created RFM data set, scaled RFM dataset and scaler (joblib), uploaded to S3 bucket with prefix `processed/`.
    
    a. sklearn K - Means: Used the elbow method with silhouette score to determine the value of K, in my implementation, I chose the value of 4. 

    b. SageMaker built - in KMeans implementation: This path was used to check which implementation is performing better. 
    
        * Saved the model as a RecordIO - protobuf and then saved the model to an S3 bucket as a tar.gz file.
        * Created a real-time endpoint with the saved model and used it for inference. 

5. The inference consisted of 4 segments namely - *Champions*, *At-risk*, *New*, *Dormant*


## Choosing `k`

![Choosing K: elbow and silhouette](../figures/07_choosing_k.png)

### Elbow method 
This shows a smooth decay instead of a sharp bend that could have been more conclusive of choosing the value of `k`. 
Thus, I went forward with Silhouette score to further tune my choice on the basis of data. 

### Silhouette Analysis

As per the data - 

|   k |   inertia |   silhouette |   inertia_diff |   silhouette_diff |
|----:|----------:|-------------:|---------------:|------------------:|
|   2 |   6481.23 |     0.43294  |        nan     |     nan           |
|   3 |   4867.85 |     0.33651  |      -1613.38  |      -0.0964305   |
|   4 |   3938.51 |     0.337134 |       -929.337 |       0.000624728 |
|   5 |   3295.98 |     0.316097 |       -642.534 |      -0.0210371   |
|   6 |   2855.01 |     0.313329 |       -440.965 |      -0.00276824  |
|   7 |   2548.91 |     0.309975 |       -306.097 |      -0.00335393  |
|   8 |   2336.78 |     0.300782 |       -212.137 |      -0.00919351  |
|   9 |   2155.65 |     0.281653 |       -181.129 |      -0.0191284   |
|  10 |   1999.9  |     0.278665 |       -155.745 |      -0.00298828  |


From the data and the graph of Silhouette analysis - it peaks at `k = 2` at 0.433 and drops to 0.336 at `k=3`, which is around 0.096 drop. 
Moving forward - `k=3` and `k=4` is almost identical; where the difference is ~ 0. I have inferred this as noise where silhouette cannot distinguish in between them. 

As per Silhouette analysis, the best value of `k` should be **2**. However, there is one big caveat for this - with `k=2`; we are only distinguishing between 2 categories and those are **GOOD** and **BAD** customers. This does not provide us any answers to the business ask here. 

This segmentation does not work commercially as we cannot run any campaign against two buckets of customer that are this broad. 

On the contrary, the business ask here is that we have to distinguish loyal customers from at - risk and dormant customers. 

That is why - we profiled the customers first and then came to the decision that `k=4` is the best way forward as it involves the classes that we need. 

## sklearn vs SageMaker built-in KMeans 

The core difference between the two implementations is - 

| Implementation | Mean Squared Distance (MSD) on 4,338 customers|
| -------------- | ----- |
| Sklearn        | 0.9079|
| SageMaker      | 0.9386|

While `sklearn` is about 2% better here; this was a bit of a surprise as the SageMaker's implementation of KMeans is built for better performance, however, it is built for datasets that do not fit in the memory easily and thus, uses mini-batching and center over-provisioning to scale. 

However, with our dataset that is of a few thousands rows along with 3 dimensions only; there is no scaling problem. 

In addition to that, the `skLearn`'s implementation let us reproduce our results on the same dataset, however, SageMaker's implementation does not have any such possibility and thus, depending on the number of times that the notebook was run, every time, I was getting a different value. 
Repeated training runs with identical hyperparameters produced different cluster assignments and different MSDs. The built-in algorithm exposes no seed parameters, so runs cannot be pinned; `sklearn` with `random_state=42` reproduces exactly. 

> Despite different algorithms, different random starts and no shared seed, both implementations recovered the same 4 archetypes - and all the 716 `sklearn` *Champions* fell inside SageMaker's *Champions* cluster. With a silhouette of only 0.33, the clusters genuinely overlap, so this cross-implementation agreement is the evidence that the structure is real rather than an artifact of one model's initialization.  

The Adjusted Rand Index comes up to `0.618` which is a substantial but partial agreement. 

> The ARI of 0.618 localizes about 500 customers who change segment depending on the model - 217 move between `At-risk` and `Champions`, 302 between `Dormant` and `At-risk`. **The inference** - do not make irreversible decisions at the boundary, i.e., writing off a customer who is 300 days gone is safe; however, writing off one at 110 days, whom the other model still calls recoverable, is not.

I would choose the `sklearn` implementation for this use case, as we do not have that much data that needs the scaling power of SageMaker's implementation and unlike SageMaker, we can easily reproduce the results with `sklearn`.

## Limitations

It should be noted that I dropped around ~135,000 rows, which is almost 25% of the transactions as they did not have any `CustomerID`. This segmentation only covers identified customers, however, those rows represent real revenue that cannot be attributed to any customer. 

In addition to that, I do feel that log-transform of the Recency slightly overcorrected (1.25 -> -0.38). 

## Running it yourself

1. `git clone https://github.com/thegeekbong/Customer-Segmentation-using-KMeans.git && cd Customer-Segmentation-using-KMeans`
2. `python -m venv .venv && source .venv/bin/activate`
3. `pip install -r requirements-sm2.txt`
4. `cp .env.example .env` and set `PORTFOLIO_BUCKET` to a bucket you own.
5. Download Online_Retail.csv from UCI into `data/`
6. Run the notebooks in numerical order.

> Notebooks 01 and 02 (concepts, Lloyd's from scratch) need no AWS account.


## Cost

* It is better to have AWS credits. Notebooks 01 and 02 can run locally without any AWS credentials.
* For SageMaker's implementation -
   * Endpoints are billed continuously while they exist, make sure you delete the endpoints that you create.
   * Training and processing jobs are only billed on a per second basis when they run.
* It is best to stop the space when you are not using it; just closing the browser tab or window does not stop it.

----

*Don't fret, complete the journey, enjoy it.*
