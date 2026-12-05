"""Load CSV -> SQLite -> SQL aggregation -> CSV reports & plots."""
from pathlib import Path
import sqlite3
from contextlib import closing
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / 'sql'


ORDER_FIELDS = {'order_id', 'order_date', 'product_id', 'quantity', 'channel', 'status'}
PRODUCT_FIELDS = {'product_id', 'category', 'unit_price', 'unit_cost'}


def validate_inputs(orders, products):
    """Stop before joining if source data would misstate the KPI totals."""
    for name, frame, fields in (
        ('orders', orders, ORDER_FIELDS),
        ('products', products, PRODUCT_FIELDS),
    ):
        missing = fields.difference(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing required columns: {', '.join(sorted(missing))}")
        if frame.empty or frame[list(fields)].isna().any().any():
            raise ValueError(f'{name}: empty input or missing required values')

    if not orders.order_id.is_unique:
        raise ValueError('orders: duplicate order_id')
    if not products.product_id.is_unique:
        raise ValueError('products: duplicate product_id would multiply order rows')
    if not orders.product_id.isin(products.product_id).all():
        raise ValueError('orders: unknown product_id')
    qty = pd.to_numeric(orders.quantity, errors='coerce')
    if not (qty.gt(0) & qty.mod(1).eq(0)).all():
        raise ValueError('orders: quantity must be a positive integer')
    if not orders.status.isin(['completed', 'cancelled', 'returned']).all():
        raise ValueError('orders: unknown status')
    if pd.to_datetime(orders.order_date, format='%Y-%m-%d', errors='coerce').isna().any():
        raise ValueError('orders: invalid order_date')
    price = pd.to_numeric(products.unit_price, errors='coerce')
    cost = pd.to_numeric(products.unit_cost, errors='coerce')
    if not (price.ge(cost) & cost.ge(0) & price.lt(float('inf'))).all():
        raise ValueError('products: require finite unit price >= unit cost >= 0')


def build(root=ROOT):
    data, reports, figures = (root / path for path in ('data', 'reports', 'figures'))
    products = pd.read_csv(data / 'products_synthetic.csv')
    orders = pd.read_csv(data / 'orders_synthetic.csv')
    validate_inputs(orders, products)
    reports.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    # File-backed database is reproducible; replace tables on each run.
    db = root / 'sales.sqlite'
    with closing(sqlite3.connect(db)) as con, con:
        orders.to_sql('orders', con, if_exists='replace', index=False)
        products.to_sql('products', con, if_exists='replace', index=False)
        summary = pd.read_sql_query((SQL/'metrics.sql').read_text(encoding='utf-8'), con)
        daily = pd.read_sql_query('''SELECT order_date,
          ROUND(SUM(CASE WHEN status='completed' THEN quantity*unit_price ELSE 0 END),2) net_sales,
          SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) completed_orders
          FROM orders JOIN products USING(product_id) GROUP BY order_date ORDER BY order_date''', con)
        categories = pd.read_sql_query('''SELECT category,
          ROUND(SUM(CASE WHEN status='completed' THEN quantity*unit_price ELSE 0 END),2) net_sales,
          ROUND(SUM(CASE WHEN status='completed' THEN quantity*(unit_price-unit_cost) ELSE 0 END),2) product_contribution
          FROM orders JOIN products USING(product_id) GROUP BY category ORDER BY net_sales DESC''', con)
        channels = pd.read_sql_query('''SELECT channel, COUNT(*) orders,
          SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) completed_orders,
          SUM(CASE WHEN status='returned' THEN 1 ELSE 0 END) returned_orders,
          SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END) cancelled_orders,
          ROUND(100.0*SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END)/COUNT(*),2) completion_rate_pct,
          ROUND(100.0*SUM(CASE WHEN status='returned' THEN 1 ELSE 0 END)/COUNT(*),2) return_share_pct,
          ROUND(100.0*SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END)/COUNT(*),2) cancellation_share_pct,
          ROUND(SUM(CASE WHEN status='completed' THEN quantity*unit_price ELSE 0 END),2) net_sales
          FROM orders JOIN products USING(product_id) GROUP BY channel ORDER BY net_sales DESC, channel''', con)
        statuses = pd.read_sql_query('SELECT status, COUNT(*) orders FROM orders GROUP BY status', con)
    for name, df in [('summary',summary),('daily',daily),('categories',categories),('channels',channels),('statuses',statuses)]:
        df.to_csv(reports/f'{name}.csv', index=False)
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(pd.to_datetime(daily.order_date), daily.net_sales)
    ax.set(title='Daily net sales (synthetic data)', ylabel='RUB', xlabel='Date')
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(figures/'daily_sales.png',dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(categories.category, categories.product_contribution)
    ax.set(title='Product contribution by category',ylabel='RUB (excludes fixed costs)')
    fig.tight_layout();fig.savefig(figures/'category_contribution.png',dpi=145);plt.close(fig)
    print('Success: reports and figures generated.')
    print(summary.to_string(index=False))
    return {'summary':summary,'daily':daily,'categories':categories,'channels':channels,'statuses':statuses}

if __name__ == '__main__':
    build()
